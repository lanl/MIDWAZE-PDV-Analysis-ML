#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Aug  1 14:46:23 2024

@author: susser
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.mlab import specgram

import os
import sys
sys.path+=[os.path.dirname(os.path.abspath(__file__))]

from loadDigPython import PDVDataFileReader
from MIDWAZEModels import singleVTraceExtractor

from IPython import get_ipython
get_ipython().magic('matplotlib inline')


#!!!!!!!!VERY IMPORTANT!!!!!!!!
#detail level = 1 means only extract velocities centered on every 1024th data point
#detail level = 2 means extract around every 512th data point
#etc until 1 velocity per data point
#each time you increase detail level by by 1, MIDWAZE runtime approximately doubles
#velocities obtained at one detail level aren't going to change if you rerun MIDWAZE at a higher detail level; there will just be more velocities extracted
#runtime should be the only downside to increasing the detail level
detailLevel=1 #for a good balance of code speed and time resolution, try detailLevel=4

#cutoff confidence for activation matrix
#if confidence is higher than this, then we keep the extracted velocity
#if confidence is lower than this, we do NOT keep the extracted velocity
aMatrixCutoffConfidence=0.25

#laser wavelength in nanometers, in case you want to change it for some reason
wavelengthNm=1550

#parameters for making a pretty spectrogram
tickWidth=5
tickLength=10
titleSize=20
axisLabelSize=12
axisNumberSize=20
NFFT=1024
noverlap=int(NFFT/2)

#set up a reader to read dig files
folder=os.path.dirname(os.path.abspath(__file__))
reader=PDVDataFileReader(folder)

#choose the state dictionary (training) version
stateDictFile=folder+"/svte153_AMATRIX"

#run through all the dig files
#MIDWAZE can actually batch process multiple datasets at a time, assuming they have exactly the same number of samples, but for simplicity we'll do them one at a time
for fileNum in np.arange(reader.numFiles):
    reader.nextFile()
    maxVelocityMps=reader.file.sampleRateMHz/2*wavelengthNm/2 / 1E3 #Mps = meters per second
    model = singleVTraceExtractor(stateDictFile=stateDictFile,
                                  sampleRateMHz=reader.file.sampleRateMHz,
                                  wavelengthNm=wavelengthNm,
                                  fSolverDetailLevel=detailLevel)
    model.eval()

    #the output comes in five parts:
    #the isolated and remainder waveforms, meant to faithfully represent 1 surface, and everything but that 1 surface, respectively
    #the interim waveform, which is like the isolated, but is allowed to exaggerate features if doing so helps accurately extract velocities
    #the activation matrix, which tells us how confident we are that a given frequency is present in the INTERIM waveform
    #and finally the velocity extraction itself, obtained from the activation matrix
    modelOutput = model(reader.file.voltagesV,t0Us=reader.file.timesUs[0])
    interimWaveform         = modelOutput["interim"]
    isolatedWaveform        = modelOutput["isolated"]
    remainderWaveform       = modelOutput["remainder"]
    fSolverActivationMatrix = modelOutput["aMatrix"]
    outputVelocitiesMps     = modelOutput["velocities"]
    outputTimesUs           = modelOutput["times"]
    #time and boundary info
    extent=[outputTimesUs[0],outputTimesUs[-1],0,maxVelocityMps]
    
    #let's distinguish between high confidence points (confidence > aMatrixCutoffConfidence, drawn blue) and low confidence points (confidence < aMatrixCutoffConfidence, drawn red)
    #the way the model works, it doesn't actually know where a surface's trace begins or ends; that's inferred by the existence of a contiguous low confidence region
    aMatrixConfidenceAboveCutoff=fSolverActivationMatrix.max(axis=-1)>aMatrixCutoffConfidence
    highConfidenceOutputVelocitiesMps=outputVelocitiesMps[aMatrixConfidenceAboveCutoff]
    highConfidenceOutputTimesUs=outputTimesUs[aMatrixConfidenceAboveCutoff]
    lowConfidenceOutputVelocitiesMps=outputVelocitiesMps[~ aMatrixConfidenceAboveCutoff]
    lowConfidenceOutputTimesUs=outputTimesUs[~ aMatrixConfidenceAboveCutoff]

    #just for reference, let's look at the original spectrogram    
    pxx, freqsSpec, timesSpec = specgram(reader.file.voltagesV,NFFT=NFFT,noverlap=NFFT//2)
    img = plt.imshow(10*np.log10(pxx[::-1]),cmap="Greys",extent=extent)
    consistentClim=img.get_clim()
    plt.ylim(0,maxVelocityMps)
    plt.gca().set_aspect(0.5*(extent[1]-extent[0])/maxVelocityMps)
    plt.title(f"{reader.file.fileName}\nOriginal",fontsize=titleSize)
    plt.xlabel("Time (µs)",fontsize=axisLabelSize)
    plt.ylabel("Velocity (m/s)",fontsize=axisLabelSize)
    plt.show()

    #and let's look at that spectrogram again with our extracted velocity vs time profile
    #blue = high confidence, and red = low confidence
    pxx, freqsSpec, timesSpec = specgram(reader.file.voltagesV,NFFT=NFFT,noverlap=NFFT//2)
    img = plt.imshow(10*np.log10(pxx[::-1]),cmap="Greys",extent=extent)
    img.set_clim(consistentClim)
    plt.scatter(highConfidenceOutputTimesUs,highConfidenceOutputVelocitiesMps,c="blue",s=0.1)
    plt.scatter(lowConfidenceOutputTimesUs,lowConfidenceOutputVelocitiesMps,c="red",s=0.1)
    plt.ylim(0,maxVelocityMps)
    plt.gca().set_aspect(0.5*(extent[1]-extent[0])/maxVelocityMps)
    plt.title(f"{reader.file.fileName}\nOriginal",fontsize=titleSize)
    plt.xlabel("Time (µs)",fontsize=axisLabelSize)
    plt.ylabel("Velocity (m/s)",fontsize=axisLabelSize)
    plt.show()

    #now let's peek a bit under the hood, at the "interim" spectrogram; ideally, the interim is the original, but with everything but the surface of interest "wiped away"
    pxx, freqsSpec, timesSpec = specgram(interimWaveform,NFFT=NFFT,noverlap=NFFT//2)
    img = plt.imshow(10*np.log10(pxx[::-1]),cmap="Greys",extent=extent)
    img.set_clim(consistentClim)
    plt.ylim(0,maxVelocityMps)
    plt.gca().set_aspect(0.5*(extent[1]-extent[0])/maxVelocityMps)
    plt.title(f"{reader.file.fileName}\nInterim",fontsize=titleSize)
    plt.xlabel("Time (µs)",fontsize=axisLabelSize)
    plt.ylabel("Velocity (m/s)",fontsize=axisLabelSize)
    plt.show()

    #let's peak more under the hood, at the activation matrix
    img = plt.imshow(fSolverActivationMatrix.swapaxes(0,1)[::-1],cmap="Greys",extent=extent)
    plt.gca().set_aspect(0.5*(extent[1]-extent[0])/maxVelocityMps)
    plt.title(f"{reader.file.fileName}\nActivation Matrix (Linear View)",fontsize=titleSize)
    plt.xlabel("Time (µs)",fontsize=axisLabelSize)
    plt.ylabel("Velocity (m/s)",fontsize=axisLabelSize)
    plt.show()

    #but a linear view of the activation matrix doesn't do a good job of showing smeared-out "confidence mass" aside from the most confident pixels
    #let's look at the log of the activation matrix (plus a small constant to avoid -inf) to see those
    #let's show the velocity extraction again so we can visually see how extra "confidence mass" off the main confident pixels drag our estimate slightly up or down
    img = plt.imshow(np.log(fSolverActivationMatrix.swapaxes(0,1)[::-1]+0.00001),cmap="Greys",extent=extent)
    plt.scatter(highConfidenceOutputTimesUs,highConfidenceOutputVelocitiesMps,c="blue",s=0.1)
    plt.scatter(lowConfidenceOutputTimesUs,lowConfidenceOutputVelocitiesMps,c="red",s=0.1)
    plt.gca().set_aspect(0.5*(extent[1]-extent[0])/maxVelocityMps)
    plt.title(f"{reader.file.fileName}\nActivation Matrix (Log View)",fontsize=titleSize)
    plt.xlabel("Time (µs)",fontsize=axisLabelSize)
    plt.ylabel("Velocity (m/s)",fontsize=axisLabelSize)
    plt.show()
