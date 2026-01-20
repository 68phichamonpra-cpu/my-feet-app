from flask import Flask, request, render_template, send_from_directory
import cv2
import numpy as np
import os
import math
import uuid
from datetime import datetime # Import datetime for current year in footer
from numba import njit, prange
from flask import jsonify

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['RESULT_FOLDER'] = 'static/results'


@app.route('/upload', methods=['POST'])
def upload_file():








    # =====================================================
    # 1) รับไฟล์จากผู้ใช้
    # =====================================================
    if 'file' not in request.files:
        return "❌ ไม่พบไฟล์"

    file = request.files['file']
    if file.filename == '':
        return "❌ ไม่ได้เลือกไฟล์"

    filename = str(uuid.uuid4()) + os.path.splitext(file.filename)[1]
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    # =====================================================
    # 2) อ่านภาพ
    # =====================================================
    img = cv2.imread(filepath)
    if img is None:
        return "❌ อ่านภาพไม่ได้"

    original_img = img.copy()

    # =====================================================
    # 3) แยกรอยเท้า (Threshold)
    # =====================================================
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    gray = clahe.apply(gray)
    blur = cv2.GaussianBlur(gray, (5,5), 0)

    mask = cv2.adaptiveThreshold(
        blur,255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,51,5
    )

    kernel = np.ones((11,11), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)

    # =====================================================
    # 4) หา contour ใหญ่สุด = เท้า
    # =====================================================
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if len(contours) == 0:
        return "❌ ไม่พบรอยเท้า"

    foot_contour = max(contours, key=cv2.contourArea)

    foot_mask = np.zeros_like(mask)
    cv2.drawContours(foot_mask, [foot_contour], -1, 255, -1)

    # =====================================================
    # 5) เติมพื้นที่ช่องโหว่ในรอยเท้า (Hole Filling)
    # =====================================================
    h, w = foot_mask.shape
    floodfill = foot_mask.copy()
    mask_ff = np.zeros((h+2, w+2), np.uint8)

    cv2.floodFill(floodfill, mask_ff, (0,0), 255)
    floodfill_inv = cv2.bitwise_not(floodfill)

    foot_mask_filled = foot_mask | floodfill_inv

    # =====================================================
    # 6) หาแกนเท้า (Foot Axis) ด้วย PCA
    # =====================================================
    pts = np.column_stack(np.where(foot_mask_filled > 0)).astype(np.float32)

    mean, eigenvectors = cv2.PCACompute(pts, mean=None)
    axis_vector = eigenvectors[0]

    angle = np.arctan2(axis_vector[1], axis_vector[0]) * 180 / np.pi

    # =====================================================
    # 7) หมุนภาพให้เท้าตั้งตรง
    # =====================================================
    center = (w//2, h//2)
    rot_mat = cv2.getRotationMatrix2D(center, angle-90, 1.0)

    rotated_mask = cv2.warpAffine(
        foot_mask_filled, rot_mat, (w, h),
        flags=cv2.INTER_NEAREST
    )

    rotated_img = cv2.warpAffine(
        original_img, rot_mat, (w, h)
    )

    # =====================================================
    # 8) ตรวจสอบว่าหัวเท้าหันขึ้นหรือไม่ (Flip correction)
    # =====================================================
    ys, xs = np.where(rotated_mask > 0)
    top_area = np.sum(ys < h*0.25)
    bottom_area = np.sum(ys > h*0.75)

    # ถ้าพื้นที่หนักไปอยู่ล่าง → กลับภาพ
    if bottom_area > top_area:
        rotated_mask = cv2.flip(rotated_mask, 0)
        rotated_img  = cv2.flip(rotated_img, 0)

    # =====================================================
    # 9) ตัดนิ้วเท้าออก (Largest Circle Detection)
    # =====================================================
    dist = cv2.distanceTransform(rotated_mask, cv2.DIST_L2, 5)
    minVal, maxVal, minLoc, maxLoc = cv2.minMaxLoc(dist)

    toe_center = maxLoc
    toe_radius = int(maxVal * 0.9)

    toe_mask = np.zeros_like(rotated_mask)
    cv2.circle(toe_mask, toe_center, toe_radius, 255, -1)

    # ลบนิ้วออกจากเท้า
    rotated_mask_no_toe = cv2.subtract(rotated_mask, toe_mask)

    # =====================================================
    # 10) หา top / bottom ใหม่ หลังตัดนิ้ว
    # =====================================================
    ys, xs = np.where(rotated_mask_no_toe > 0)
    if len(ys) == 0:
        return "❌ ไม่พบพื้นที่เท้าหลังตัดนิ้ว"

    top_y = np.min(ys)
    bottom_y = np.max(ys)
    foot_length = bottom_y - top_y

    if foot_length <= 0:
        return "❌ ความยาวเท้าผิดพลาด"

    # =====================================================
    # 11) แบ่งพื้นที่ A B C
    # =====================================================
    h1 = int(top_y + foot_length / 3)
    h2 = int(top_y + 2 * foot_length / 3)

    mask_A = np.zeros_like(rotated_mask_no_toe)
    mask_B = np.zeros_like(rotated_mask_no_toe)
    mask_C = np.zeros_like(rotated_mask_no_toe)

    mask_A[top_y:h1, :] = rotated_mask_no_toe[top_y:h1, :]
    mask_B[h1:h2, :]    = rotated_mask_no_toe[h1:h2, :]
    mask_C[h2:bottom_y+1, :] = rotated_mask_no_toe[h2:bottom_y+1, :]

    # =====================================================
    # 12) คำนวณพื้นที่
    # =====================================================
    area_A = int(np.sum(mask_A > 0))
    area_B = int(np.sum(mask_B > 0))
    area_C = int(np.sum(mask_C > 0))

    total_area = area_A + area_B + area_C
    arch_index = area_B / total_area

    # =====================================================
    # 13) แปลผลชนิดเท้า
    # =====================================================
    if arch_index > 0.26:
        foot_type = "Flat Foot (เท้าแบน)"

    else:
        foot_type = "Normal Foot (ปกติ)"
