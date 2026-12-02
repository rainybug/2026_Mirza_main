import cv2
import numpy as np
from matplotlib import pyplot as plt

def click_handler(event, x, y, flags, data):
    if event == cv2.EVENT_LBUTTONDOWN:
        cv2.circle(data['im'],(x,y),3,(0,0,255),-1)
        cv2.imshow('image', data['im'])
        
        if len(data['points']) < 4 :
            data['points'].append([x,y])

def get_four_points(im):
    data = {}
    data['im'] = im.copy()
    data['points'] = []
    
    cv2.imshow('image', im)
    cv2.setMouseCallback('image', click_handler, data)
    cv2.waitKey()
    
    points = np.array(data['points'], dtype=float)
    
    return points