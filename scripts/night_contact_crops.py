import cv2
import numpy as np
from prepare_night_contact_review import OUT,SOURCE
def main():
    cap=cv2.VideoCapture(str(SOURCE))
    for t,x,y,w,h in [(23,1850,520,350,140),(68,2520,560,350,180)]:
        panels=[]
        for i in range(8):
            frame=round(t*25)+i*3
            cap.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,im=cap.read();assert ok
            crop=im[y:y+h,x:x+w]
            panel=np.zeros((h+30,w,3),np.uint8);panel[30:]=crop
            cv2.putText(panel,f'{frame} origin {x},{y}',(4,22),0,.6,(255,255,255),1)
            panels.append(cv2.resize(panel,None,fx=2,fy=2))
        cv2.imwrite(str(OUT/f'burst-{t}.jpg'),np.vstack([np.hstack(panels[k:k+2]) for k in range(0,8,2)]))
    cap.release()
if __name__=='__main__':main()
