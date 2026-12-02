import cv2
import numpy as np
from points import get_four_points
from matplotlib import pyplot as plt
img = cv2.imread('../base_image/test4.png')
target = img.copy() # 사본 이미지

cv2.imshow('img', img)

isDragging = False                      # 마우스 드래그 상태 저장 
x0, y0, w, h = -1,-1,-1,-1              # 영역 선택 좌표 저장
blue, red = (255,0,0),(0,0,255)         # 색상 값 

def onMouse(event,x,y,flags,param):     # 마우스 이벤트 핸들 함수  ---①
    global isDragging, x0, y0, img      # 전역변수 참조
    if event == cv2.EVENT_LBUTTONDOWN:  # 왼쪽 마우스 버튼 다운, 드래그 시작 ---②
        isDragging = True
        x0 = x
        y0 = y
    elif event == cv2.EVENT_MOUSEMOVE:  # 마우스 움직임 ---③
        if isDragging:                  # 드래그 진행 중
            img_draw = img.copy()       # 사각형 그림 표현을 위한 이미지 복제
            # 매번 같은 이미지에 사각형을 그리면 사각형이 누적된 채 그려져서 보기 좋지 않기 때문
            cv2.rectangle(img_draw, (x0, y0), (x, y), blue, 2) # 드래그 진행 영역 표시
            cv2.imshow('img', img_draw) # 사각형 표시된 그림 화면 출력
    elif event == cv2.EVENT_LBUTTONUP:  # 왼쪽 마우스 버튼 업 ---④
        if isDragging:                  # 드래그 중지
            isDragging = False          
            w = x - x0                  # 드래그 영역 폭 계산
            h = y - y0                  # 드래그 영역 높이 계산
            print("x:%d, y:%d, w:%d, h:%d" % (x0, y0, w, h))
            if w > 0 and h > 0:         # 폭과 높이가 음수이면 드래그 방향이 옳음 ---⑤
                img_draw = img.copy()   # 선택 영역에 사각형 그림을 표시할 이미지 복제
                # 선택 영역에 빨간 사각형 표시
                cv2.rectangle(img_draw, (x0, y0), (x, y), red, 2) 
                cv2.imshow('img', img_draw) # 빨간 사각형 그려진 이미지 화면 출력
                roi = img[y0:y0+h, x0:x0+w] # 원본 이미지에서 선택 영영만 ROI로 지정 ---⑥
                cv2.imshow('cropped', roi)  # ROI 지정 영역을 새창으로 표시
                cv2.moveWindow('cropped', 0, 0) # 새창을 화면 좌측 상단에 이동
                cv2.imwrite('../base_image/cropped_4.png', roi)   # ROI 영역만 파일로 저장 ---⑦
                
                plt.imshow(roi[:,:,::-1]) # 잘라낸 영역 보여줌
                plt.xticks([])
                plt.yticks([])
                plt.show()
                print("../base_image/cropped_4.png")
            else:
                cv2.imshow('img', img)  # 드래그 방향이 잘못된 경우 사각형 그림이 없는 원본 이미지 출력
                print("좌측 상단에서 우측 하단으로 영역을 드래그 하세요.")

cv2.setMouseCallback('img', onMouse) # 마우스 이벤트 등록 ---⑧

cv2.waitKey(0)

"""
ここで斜め補正
"""

##영역 선택##

img_src = cv2.imread('../base_image/cropped_4.png')
target = img_src.copy() # 사본 이미지

dst_size = (400, 300, 3)
img_dst = np.zeros(dst_size, np.uint8)

points_src = get_four_points(img_src)

points_dst = np.array([ 0, 0, dst_size[1], 0,
                       dst_size[1], dst_size[0], 0, dst_size[0] ], dtype=float)

points_dst = points_dst.reshape(4,2)

h, status = cv2.findHomography(points_src, points_dst)

img_dst = cv2.warpPerspective(img_src, h, (dst_size[1], dst_size[0]))

cv2.imshow('result', img_dst)

cv2.waitKey(0)


#####

##추출 및 전처리##

gray = cv2.cvtColor(img_src, cv2.COLOR_BGR2GRAY)

ret, otsu = cv2.threshold(gray, -1, 255, cv2.THRESH_BINARY|cv2.THRESH_OTSU)

contours, hierarchy = cv2.findContours(otsu, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
print(hierarchy)

COLOR = (0,200,0) # 녹색

for cnt in contours:
    x, y, width, height = cv2.boundingRect(cnt)
    # 사각형 그리기
    cv2.rectangle(target, (x,y), (x+width, y+height), COLOR, 2)
    
    print("left-high :", (x,y))


cv2.imshow('gray', gray)
cv2.imshow('otsu', otsu)
cv2.imshow('contour', target)

cv2.imwrite('result/test4c_gray.jpg', gray)
cv2.imwrite('result/test4c_otsu.jpg', otsu)
cv2.imwrite('result/test4c_rec.jpg', target)

"""
ここまで領域選択
"""


"""
idx=1
for cnt in contours:
    if cv2.contourArea(cnt)>2500:
        x, y, width, height = cv2.boundingRect(cnt)
        cv2.rectangle(target, (x,y), (x+width, y+height), COLOR, 2)
        
        crop = img[y:y+height, x:x+width]
        cv2.imshow(f'cardCrop_{idx}', crop)
        cv2.imwrite(f'cardCrop_{idx}.png', crop) # 파일 저장
        idx+=1
        
"""

cv2.waitKey(0)
cv2.destroyAllWindows()