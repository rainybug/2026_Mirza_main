import cv2
img = cv2.imread('img/logotype.png')
target = img.copy() # 사본 이미지

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
ret, otsu = cv2.threshold(gray, -1, 255, cv2.THRESH_BINARY|cv2.THRESH_OTSU)
# cv2.findContours() = 윤곽선 검출하는 함수
# 윤곽선 정보, 윤곽선 계층 구조            #이미지, 윤곽선 찾는 모드, 윤곽선 찾을 때 사용하는 근사치 방법
contours, hierarchy = cv2.findContours(otsu, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

# 윤곽선 그리기
COLOR = (0,200,0) # 녹색
# 대상 이미지, 윤곽선 정보, 인덱스 값(해당 윤곽선), 색, 두께
# -1이면 모든 윤곽선
cv2.drawContours(target, contours, -1, COLOR, 2)

cv2.imshow('img', img)
cv2.imshow('gray', gray)
cv2.imshow('otsu', otsu)
cv2.imshow('contour', target)
cv2.waitKey(0)
cv2.destroyAllWindows()