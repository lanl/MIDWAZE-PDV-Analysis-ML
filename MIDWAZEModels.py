#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Aug 25 13:14:29 2025

@author: susser
"""
import numpy as np

import torch
import torch.nn as nn
from torchaudio.models import HDemucs #HDemucs (aka Demucs v3) paper: https://arxiv.org/pdf/2111.03600


#I dummied subbandWaveforms out before sending this version of the code out
#subbandWaveforms was just meant to allow us to increase the height of our activation matrix from 360 pixels to 720, 1080, etc, but it's incomplete
#I'd have removed it entirely, but for now it's easier to keep it like this to keep agreement between tensor shapes and make it easier to transition to a completed version of subbandWaveforms
def subbandWaveforms(waveform,numFreqBands,subbandLength=1024):
    waveform=waveform[:,:waveform.shape[-1]//subbandLength*subbandLength]
    return waveform.reshape(waveform.shape[0],1,-1,subbandLength)

#this is the main MIDWAZE class, for now
#it's responsible for MIDWAZE's surface velocity trace features, which are currently its only features
#if new features are added, such as ejecta feature extraction, they will need to have their own classes
#the workflow is: raw PDV data -> HDemucs (aka Demucs v3) -> interim data -> CREPE -> activation matrix -> velocity extraction
class singleVTraceExtractor(nn.Module):
    def __init__(self,stateDictFile,sampleRateMHz,wavelengthNm,fSolverDetailLevel=1,windowSize=1024,numFreqBands=1,freezeFilter=False,freezeFSolver=False):
        super(singleVTraceExtractor,self).__init__()
        self.windowSize=windowSize
        self.numFreqBands=numFreqBands
        self.sampleTimeUs=1/sampleRateMHz
        self.maxVelocityMps=sampleRateMHz/2*wavelengthNm/2*1E-3 #Mps = meters per second

        #take care of detail level stuff
        detailMin=1
        detailMax=int(np.log2(windowSize)+1)
        if fSolverDetailLevel==-1:
            fSolverDetailLevel=detailMax
        if fSolverDetailLevel not in range(detailMin,detailMax+1):
            print(f"Sorry, but fSolverDetailLevel={fSolverDetailLevel} is not supported.")
            print("fSolverDetailLevel must be an integer between 1 and 11, inclusive.")
            print("1 = least detail (1 frequency solved per 1024 samples), and 11 = full detail (1 frequency solved per 1 sample")
            return
        self.fSolverDetailLevel=fSolverDetailLevel
        effectiveWindowSize=windowSize*numFreqBands
        self.fSolverStep=effectiveWindowSize//(2**(self.fSolverDetailLevel-1))

        #filter/separator (HDemucs), with the option to freeze training if you don't want it to learn more
        self.filter=HDemucs(sources=np.array(['Isolated','Interim','Remainder']),audio_channels=1) #separating the "human user" and "f solver" outputs allows hdemucs to learn how to help the f solver by exaggerating important features, potentially
        if freezeFilter == True:
            for p in self.filter.parameters():
                p.requires_grad = False

        #frequency/velocity extractor, with the option to freeze training if you don't want it to learn more
        self.fSolver=Crepe(windowSize=windowSize,numFreqBands=self.numFreqBands)
        if freezeFSolver == True:
            for p in self.fSolver.parameters():
                p.requires_grad = False

        #and finally let's load in the state dictionary holding everything MIDWAZE has learned
        self.loadState(stateDictFile)

    #load previously trained weights and biases
    def loadState(self,stateDictFile):
        if torch.cuda.is_available() == True:
            	stateDictToLoad=torch.load(stateDictFile)
        else:
            stateDictToLoad=torch.load(stateDictFile,map_location=torch.device('cpu'))
        currentStateDict=self.state_dict()
        mismatchedKeySizes=0
        #the "for key..." below is hacked together for compatibility between pre- and post- subbandWaveforms versions of the code
        #should be cleaned up at some point, for the sake of professionalism
        for key in currentStateDict:
            if stateDictToLoad[key].shape != currentStateDict[key]:
                stateDictToLoad[key]=stateDictToLoad[key].reshape(currentStateDict[key].shape)
                mismatchedKeySizes+=1
        self.load_state_dict(stateDictToLoad)

    #this is where the model actually acts on some input waveform or batch of input waveforms, x
    def forward(self,x,t0Us=0,randomFSolveChunkStartingPoint=0):
        #let's let the user be a little lazy about inputting a proper float32 tensor with a batch dimension

        returnWithoutBatchDimension=False
        if x.ndim == 1:
            x=x[None,:]
            t0Us=torch.Tensor([t0Us])[None,:]
            returnWithoutBatchDimension=True

        returnANumpyArray=False
        if torch.is_tensor(x) == False:
            if isinstance(x,np.ndarray):
                returnANumpyArray=True
            x=torch.Tensor(x).to(torch.float32)
            if torch.cuda.is_available() == True:
                x=x.cuda()
        if torch.is_tensor(t0Us) == False:
            t0Us=torch.Tensor(t0Us)
            if torch.cuda.is_available() == True:
                t0Us=t0Us.cuda()
                
        #filter down to just one surface using an ML
        x=self.filter(x[:,None,:])
        
        x=x[:,:,0,:]

        #chunk out our filtered waveform so that each chunk is centered on a frequency we wish to solve for, and push that through our fSolver
        #depending on detail level, we'll want to solve for more frequencies and thus need more chunks centered around those points
        #if two chunks overlap (share points) we do them in separate passes, where each pass has a full set of chunks which touch but do not overlap
        effectiveWindowSize=(self.windowSize*self.numFreqBands)
        effectiveFreqPixels=self.fSolver.freqPixels*self.numFreqBands

        #we're going to fill these out as we do passes
        fSolverActivationMatrix=torch.empty((x.shape[0],x.shape[-1]//effectiveWindowSize,0,effectiveFreqPixels))
        freqOutput=torch.empty((x.shape[0],x.shape[-1]//effectiveWindowSize,0))
        x=torch.nn.functional.pad(x,((effectiveWindowSize//2-1),(effectiveWindowSize//2))) #it's not possible to center a chunk around the first and or last few points in the waveform, since there's nothing before the first or after the last; we add padding so we can

        #get all the indices needed for our set of chunks centered on frequencies of interest; the rest will not be useful
        timeIndicesForPass=torch.arange(x.shape[-1]-effectiveWindowSize+1)+randomFSolveChunkStartingPoint
        timeIndexShiftPerPass=(effectiveWindowSize//(2**(self.fSolverDetailLevel-1)))

        #let's finally do the passes, and save them their results in freqOutput and fSolverActivationMatrix
        for passNum in np.arange(0,2**(self.fSolverDetailLevel-1)):
            [freqOutputForPass,fSolverActivationMatrixForPass]=self.fSolver(x[:,0,timeIndicesForPass])
            fSolverActivationMatrix=torch.concat((fSolverActivationMatrix,fSolverActivationMatrixForPass[:,:,None,:]),axis=2)
            freqOutput=torch.concat((freqOutput,freqOutputForPass[:,:,None]),axis=2)
            timeIndicesForPass=timeIndicesForPass+timeIndexShiftPerPass
        #we want to interweave our passes, so that, for instance, if pass 1 gave us [1,3,5,7,9] and pass 2 gave us [2,4,6,8,10], then we want [1,2,3,4,5,6,7,8,9,10] as our final answer
        #this flatten and our choice of axes does this, since we basically built it as:
        #[1, 2]
        #[3, 4]
        #[5, 6]
        #etc
        #where each column is a pass, and flattening gives what we want
        fSolverActivationMatrix=fSolverActivationMatrix.flatten(start_dim=1,end_dim=2)
        freqOutput=freqOutput.flatten(start_dim=1,end_dim=2)
        timesOutputUs=t0Us+self.fSolverStep*self.sampleTimeUs*torch.arange(0,freqOutput.shape[-1])

        #let's remove that padding. We don't need it anymore
        x=x[:,:,(self.windowSize*self.numFreqBands)//2-1:-(self.windowSize*self.numFreqBands)//2] #remove padding from waveforms
        
        del freqOutputForPass; del fSolverActivationMatrixForPass #probably unnnecessary, but I hate CUDA running out of memory and I'm hoping this helps

        #let's bring all the data together into a nice, labeled package for the user
        modelOutput={"interim":x[:,0,:],"isolated":x[:,1,:],"remainder":x[:,2,:],"aMatrix":fSolverActivationMatrix,"velocities":freqOutput*self.maxVelocityMps,"times":timesOutputUs}

        #let's keep letting the user be lazy
        if returnANumpyArray == True:
            for key, value in modelOutput.items():
                modelOutput[key]=value.detach().cpu().numpy()

        if returnWithoutBatchDimension == True:
            for key, value in modelOutput.items():
                modelOutput[key]=value[0]

        return modelOutput
        #eturn [x[:,1,:],x[:,2,:],x[:,0,:],freqOutput,fSolverActivationMatrix] #output is isolated waveform, remainder waveform, interim waveform, frequency, and frequency histograms (for debugging and enforcing low variance)

#CREPE paper: https://arxiv.org/pdf/2311.08884
class Crepe(nn.Module):
    def __init__(self,windowSize=1024,numFreqBands=1):
        super(Crepe, self).__init__()
        self.epsilon=1E-5
        momentum=0.1
        
        self.freqPixels=360 #how many divisions of frequencies from 0 to nyquist are checked and avg-weighted? Default 360 as in Crepe, even though we sample frequencies evenly by not using cents
        self.numFreqBands=numFreqBands
        self.windowSize=windowSize
        windowSizes=np.array([windowSize,windowSize/8,windowSize/16,windowSize/32,windowSize/64,windowSize/128]).astype(int)
        self.layerPaddingList  = [self.calcPadding(inSize=windowSizes[0],outSize=int(windowSizes[0]/4),kernelSize=512,stride=4)]
        self.layerPaddingList += [self.calcPadding(inSize=windowSizes[1],outSize=windowSizes[1],       kernelSize= 64,stride=1)]
        self.layerPaddingList += [self.calcPadding(inSize=windowSizes[2],outSize=windowSizes[2],       kernelSize= 64,stride=1)]
        self.layerPaddingList += [self.calcPadding(inSize=windowSizes[3],outSize=windowSizes[3],       kernelSize= 64,stride=1)]
        self.layerPaddingList += [self.calcPadding(inSize=windowSizes[4],outSize=windowSizes[4],       kernelSize= 64,stride=1)]
        self.layerPaddingList += [self.calcPadding(inSize=windowSizes[5],outSize=windowSizes[5],       kernelSize= 64,stride=1)]

        self.conv1=nn.Conv3d(in_channels=   1, out_channels=1024, kernel_size=(1,1,512,), stride=(1,1,4,), padding="valid")
        self.conv2=nn.Conv3d(in_channels=1024, out_channels= 128, kernel_size=(1,1, 64,), stride=(1,1,1,), padding="valid")
        self.conv3=nn.Conv3d(in_channels= 128, out_channels= 128, kernel_size=(1,1, 64,), stride=(1,1,1,), padding="valid")
        self.conv4=nn.Conv3d(in_channels= 128, out_channels= 128, kernel_size=(1,1, 64,), stride=(1,1,1,), padding="valid")
        self.conv5=nn.Conv3d(in_channels= 128, out_channels= 256, kernel_size=(1,1, 64,), stride=(1,1,1,), padding="valid")
        self.conv6=nn.Conv3d(in_channels= 256, out_channels= 512, kernel_size=(1,1, 64,), stride=(1,1,1,), padding="valid")
        self.convList = [self.conv1, self.conv2, self.conv3, self.conv4, self.conv5, self.conv6] #have to explicitly make all the self.convN above to make sure state_dict knew about them :(

        self.relu = nn.ReLU()

        #batchNorm will confuse the heck out of you (be responsible for awful frequency extractions) while performing small tests unless you ensure the model is in .eval mode! Do not repeat my mistakes.
        self.batchNorm1=nn.BatchNorm3d(num_features=(1024),eps=self.epsilon, momentum=momentum)
        self.batchNorm2=nn.BatchNorm3d(num_features=( 128),eps=self.epsilon, momentum=momentum)
        self.batchNorm3=nn.BatchNorm3d(num_features=( 128),eps=self.epsilon, momentum=momentum)
        self.batchNorm4=nn.BatchNorm3d(num_features=( 128),eps=self.epsilon, momentum=momentum)
        self.batchNorm5=nn.BatchNorm3d(num_features=( 256),eps=self.epsilon, momentum=momentum)
        self.batchNorm6=nn.BatchNorm3d(num_features=( 512),eps=self.epsilon, momentum=momentum)
        self.batchNormList = [self.batchNorm1,self.batchNorm2,self.batchNorm3,self.batchNorm4,self.batchNorm5,self.batchNorm6]

        self.maxPool=nn.MaxPool3d(kernel_size=(1,1,2,),stride=None)
        
        self.dropOut=nn.Dropout(p=0.25)
        #self.dropOut=nn.Dropout(p=0)

        self.reshape=nn.Flatten(start_dim=-2,end_dim=-1)

        self.fullyConnected=nn.Linear(2*windowSizes[0], self.freqPixels)

        self.sigmoid=nn.Sigmoid()

        self.lossFunc=nn.BCELoss(reduction="none")
        
    def forward(self,x):
        assert (x.isnan().any()==False)
        x=subbandWaveforms(x,self.numFreqBands,self.windowSize)

        #normalize each numFreqBands*1024 long segment
        x=x-x.mean(axis=-1,keepdim=True)
        x=x/torch.clip(x.std(axis=(-3,-1),keepdim=True),1E-8,None)
        assert (x.isnan().any()==False)

        #Order of operations:
        #1) Pad the data
        #2) Convolve it
        #3) Relu-ify it
        #4) Batch Normalize it
        #5) Max Pooling (first with stride 4, rest without stride)
        #6) If drop out is enabled, drops out some values
        #I wonder if this is faster or less memory intensive vs having a separate x= for maxpool, batchNorm, etc.

        x=x[:,None,:,:]
        for layerPaddings, conv, batchNorm in zip(self.layerPaddingList, self.convList, self.batchNormList):
            #x=self.dropOut(self.maxPool(batchNorm(self.relu(conv(torch.nn.functional.pad(x,layerPaddings)))))) #one line version of the below if someone wants to test which version is faster, but the multi-line version is DEFINITELY easier to debug
            x=torch.nn.functional.pad(x,layerPaddings)
            x=conv(x)
            x=self.relu(x)
            x=batchNorm(x)
            x=self.maxPool(x)
            x=self.dropOut(x)
        x=x.permute(0,3,2,1,4)
        x=self.reshape(x) #we need the 2048-long axis to be the last one for the Flatten
        x=self.fullyConnected(x)
        x=self.sigmoid(x)
        

        fSolverActivationMatrix=x.flatten(start_dim=-2)

        effectiveFreqPixels=fSolverActivationMatrix.shape[-1]
                
        freqBins=torch.linspace(0,1,effectiveFreqPixels)
        if torch.cuda.is_available() == True:
            freqBins=freqBins.cuda()
        solvedF = (fSolverActivationMatrix/(fSolverActivationMatrix.sum(axis=-1,keepdim=True)+self.epsilon)*freqBins.expand(fSolverActivationMatrix.shape)).sum(-1)
        
        assert(solvedF.isnan().any()==False)
                
        del x

        return [solvedF,fSolverActivationMatrix]

    #calculate total padding, and then cut it as evenly as possible into two integer amounts of padding for either side
    def calcPadding(self,inSize,outSize,kernelSize,stride):
        fullPadding = torch.Tensor([stride*outSize-inSize+kernelSize])
        return (int(torch.floor(fullPadding/2)), int(torch.ceil(fullPadding/2)))
