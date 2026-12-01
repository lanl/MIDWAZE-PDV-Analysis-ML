#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 17 11:29:53 2025

@author: susser
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from PyQt5.QtWidgets import QWidget, QFileDialog
from scipy import signal

import os

#This is just the file open dialogue thingamabob, largely copied from https://pythonspot.com/pyqt5-file-dialog/
class openFilesGUI(QWidget):

    def __init__(self,path):
        super().__init__()
        self.title = 'Choose dig file(s)'
        self.left = 10
        self.top = 10
        self.width = 640
        self.height = 480
        self.path=path
        if os.path.isdir(self.path):
            self.initUI()
        else:
            self.files=[self.path]
    
    def initUI(self):
        self.setWindowTitle(self.title)
        self.setGeometry(self.left, self.top, self.width, self.height)
        self.openFileNamesDialog()
        #self.setWindowFlags(QtCore.Qt.WindowStaysOnTopHint)
    
    
    def openFileNamesDialog(self):
        options = QFileDialog.Options()
        options |= QFileDialog.DontUseNativeDialog
        files, _ = QFileDialog.getOpenFileNames(self,self.title, self.path,"All Files (*);;Python Files (*.py)", options=options)
        if files:
            self.files=np.array(files)

#This is for reading in a batch of PDV files, with each file's data actually living inside of a PDVDataFile in self.file
class PDVDataFileReader():
    def __init__(self,path,decimationFactor=1,preDecimationFilter=None):
        ex = openFilesGUI(path)
        self.fileList=ex.files
        self.decimationFactor=decimationFactor
        self.preDecimationFilter=preDecimationFilter
        self.numFiles=self.fileList.size
        self.currFileNum=-1
        self.file=None
    def nextFile(self):
        del self.file
        self.currFileNum+=1
        self.file=PDVDataFile()
        self.file.loadDig(self.fileList[self.currFileNum],decimationFactor=self.decimationFactor,preDecimationFilter=self.preDecimationFilter)

#And here's where we actually read in and store information from a dig file
class PDVDataFile():
    def __init__(self):
        pass
    def loadDig(self,file,decimationFactor=1,preDecimationFilter=None):
        [fileNameMinusExtension,extension]=os.path.splitext(file)
        self.dirName=os.path.dirname(fileNameMinusExtension)
        self.fileName=os.path.basename(fileNameMinusExtension)
        
        #find boundaries between distinct data sections (10 is ascii for carriage return)
        rawFileInput=np.fromfile(file,dtype=np.uint8)[768:768+256]
        returnElements=np.where(rawFileInput==10)[0]
        numberLines         = len(returnElements)
        startElements       = np.append(0,returnElements[:numberLines-1])
        
        #split data at boundaries so we have data sections 1, 2, etc as elements of headerLines
        headerLines=np.array([])
        for lineNum in np.arange(0,numberLines):
            headerLines=np.append(headerLines,''.join(np.array([chr(c) for c in rawFileInput[startElements[lineNum]:returnElements[lineNum]]])).replace("\n",""))
        
        #oops, we don't really care about anything non-numeric, so let's just stick to numeric data sections
        numericHeaderLines=np.array([])
        for line in headerLines:
            try:
                numericHeaderLines=np.append(numericHeaderLines,line.astype(float))
            except:
                pass
        
        #finally let's put the data sections into well-named variables, so we know what each thing means
        self.decimationFactor   = decimationFactor #Downsampling
        self.preDecimationFilter = preDecimationFilter
        numberPoints        = int(numericHeaderLines[0]) # NUMBER OF POINTS
        pointSize           = int(numericHeaderLines[1]) # BITSIZE
        self.sampleTimeUs   = numericHeaderLines[2]*1E6  # SAMPLE TIME
        time0Us             = numericHeaderLines[3]*1E6  # TIME ZERO
        sampleVoltV         = numericHeaderLines[4]      # SAMPLE VOLTAGE
        volt0V              = numericHeaderLines[5]      # VOLTAGE AT TIME ZERO
        self.sampleRateMHz=1/self.sampleTimeUs
        
        #first we need to do some processing with the voltage and time
        if pointSize == 8:
            rawFileInput=np.fromfile(file,dtype=np.uint8)
        else:
            rawFileInput=np.fromfile(file,dtype=np.uint16)
        self.voltagesV=volt0V+rawFileInput[1024:]*sampleVoltV
        self.voltageBaselineV=self.voltagesV[:100].mean()
        self.voltagesV=self.voltagesV-self.voltageBaselineV
        self.timesUs=(time0Us+self.sampleTimeUs*np.arange(0,self.voltagesV.shape[0]))
        
        if self.preDecimationFilter is not None:
            self.voltagesV=signal.sosfiltfilt(self.preDecimationFilter, self.voltagesV)
        
        #apply downsampling
        self.sampleTimeUs*=self.decimationFactor
        self.sampleRateMHz/=self.decimationFactor
        self.voltagesV=signal.resample_poly(self.voltagesV,1,self.decimationFactor)
        #self.voltagesV=signal.decimate(self.voltagesV,self.decimationFactor)
        self.timesUs=self.timesUs[::self.decimationFactor]
