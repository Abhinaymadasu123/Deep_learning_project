import cv2
import json
import argparse

data = {"points":[]}
SCALE = 1.0  


_disp_base = None
disp = None

def on_click(event,x,y,flags,paramters):
    global disp, _disp_base, SCALE, data
    if event == cv2.EVENT_LBUTTONDOWN and len(data["points"]) < 4:
        
        ox, oy = int(x / SCALE), int(y / SCALE)
        data["points"].append([ox,oy])

        
        temp = _disp_base.copy()
        for i, (px, py) in enumerate(data["points"]):
            dx, dy = int(px * SCALE), int(py * SCALE)
            cv2.circle(temp, (dx, dy), 5, (0, 255, 255), -1)
            if i > 0:
                px2, py2 = data["points"][i-1]
                cv2.line(temp, (int(px2*SCALE), int(py2*SCALE)), (dx, dy), (0, 255, 255), 2)
          
            cv2.putText(temp, str(i+1), (dx+5, dy-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)

        if len(data["points"]) == 4:
            import numpy as np
            p = np.array(data["points"], dtype=np.int32).reshape((-1,1,2))
            p_disp = (p * SCALE).astype(np.int32)
            cv2.polylines(temp, [p_disp], True, (0,255,255), 2)

       
        cv2.putText(temp, "Press 'q' to save (after 4 points) | 'r' to reset",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

        disp = temp
        cv2.imshow("ROI", disp)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_path",type=str,required=True)
    args = parser.parse_args()
    video_path = args.video_path
    source = cv2.VideoCapture(video_path)

    
    c = 0
    while True:
        ret,frame = source.read()
        if ret:
            c += 1
        if c == 10:
            break
        else:
            break

    source.release()  

    
    h, w = frame.shape[:2]
    max_w, max_h = 1280, 720
    SCALE = min(max_w / w, max_h / h, 1.0)
    disp = frame if SCALE >= 1.0 else cv2.resize(
        frame, (int(w*SCALE), int(h*SCALE)), interpolation=cv2.INTER_AREA
    )
    _disp_base = disp.copy()

    
    cv2.putText(disp, "Press 'q' to save (after 4 points) | 'r' to reset",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

    
    cv2.namedWindow("ROI", cv2.WINDOW_NORMAL)
    while True:
        cv2.setMouseCallback("ROI",on_click)
        cv2.imshow("ROI", disp)
        k = cv2.waitKey(0) & 0xFF
        if k == ord('q') and len(data["points"]) == 4:
            break
        elif k in (ord('r'), ord('R')):
            data["points"].clear()
            disp = _disp_base.copy()
           
            cv2.putText(disp, "Press 'q' to save (after 4 points) | 'r' to reset",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
            cv2.imshow("ROI", disp)
        cv2.destroyAllWindows()

    with open("annotations.json","w") as file:
        json.dump(data,file, indent=2)
        file.close()
