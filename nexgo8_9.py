import cv2, os, math
import numpy as np
from PIL import Image
from tkinter import Tk, filedialog
import io
import base64
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from flask import Flask, render_template, request, session, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename
from matplotlib.colors import ListedColormap

RUN_MODE = "batch"  # Change to "batch" for image Processing & "flask" for API server.

# Disable interactive mode
plt.ioff()
# Use 'Agg' backend for non-GUI rendering
plt.switch_backend('Agg')

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})  # Enable CORS for all routes
app.secret_key = 'secret_key'  # Required for session management
UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Groups centroids that are close together to avoid double-counting dots.
def filtered_contours(centx, centy, thresh):
    grpcntr=0; cnted=[]; centxs=[]; centys=[]
    for i in range(len(centx)):
        wgrp=1
        if i not in cnted:
            for j in range(i, len(centx)):
                if j not in cnted:
                    distval = np.linalg.norm(np.array([centx[i], centy[i]]) - np.array([centx[j], centy[j]]))
                    if distval<thresh:
                        wgrp+=1
                        cnted.append(j)
            grpcntr+=1
            centxs.append(centx[i]); centys.append(centy[i])
    return grpcntr, centxs, centys

# Counts green-ish dots inside a mask.
def getcount(mask, img):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cntr=0; cx=[]; cy=[]
    for i, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)

        # Avoid division by zero
        if perimeter == 0:
            continue
        cx1=[ct[0][0] for ct in cnt]; cy1=[ct[0][1] for ct in cnt]
        asp1=abs((max(cy1)-min(cy1))/(max(cx1)-min(cx1)))

        # circularity = 4πA/P^2 ; keep reasonably round blobs
        if (circularity := 4 * np.pi * area / (perimeter ** 2)) > 0.2 and (area>50) and (area<5500) and (0.1 < asp1 < 4.5):
            # Large blobs count extra
            if area>2750:
                cntr+=1

            M = cv2.moments(cnt)
            if M["m00"] == 0:
                continue

            # Centroid coordinates
            cvx=int(M["m10"] / M["m00"])
            cvy=int(M["m01"] / M["m00"])
            cx.append(cvx)
            cy.append(cvy)

    # Cluster close centroids (distance=30 px)
    numlist, centxs, centys = filtered_contours(cx, cy, 30)

    # Draw a red circle (BGR=(0,0,255); each channel ∈ [0,255]) at each clustered center
    for i in range(len(centxs)):
        img = cv2.circle(img, (centxs[i], centys[i]), 5, (0, 0, 255), 3)

    # Robust count = groups + “extra” large-blob increments
    return numlist+cntr, img

# Runs dot detection on multiple candidate regions and picks the best one.
def getinfo(imglist):
    lower_lab = np.array([0, 83, 140])   # LAB thresholds: a∈[83,116], b∈[140,162]
    upper_lab = np.array([0, 116, 162])
    cntrlist=[]; imglisto=[]; masks=[]

    for img in imglist:
        labimg = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        labimg[:, :, 0] = 0  # ignore L channel (L ∈ [0,255] in OpenCV)
        mask = cv2.inRange(labimg, lower_lab, upper_lab)
        cntr, img = getcount(mask, img)
        cntrlist.append(cntr)
        imglisto.append(img)
        masks.append(mask)

    if len(imglist)>0:
        idx=cntrlist.index(max(cntrlist))
        img=imglisto[idx]; mask=masks[idx]; cntr=cntrlist[idx]
        if img.shape[0]>img.shape[1]:
            combined_output=cv2.hconcat([img, cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)])
        else:
            combined_output=cv2.vconcat([img, cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)])
    else:
        cntr=0
        print("not found")
        combined_output = np.zeros((600, 125, 3), dtype=np.uint8)
    return cntr, combined_output

# -----------------------------------------------------------------------------
# is_blurry(image, threshold=100)
# Blur detector using Laplacian variance (higher variance = sharper).
# Returns (is_blurry_bool, variance_value).
# This file later calls is_blurry(..., threshold=5) during analysis.
# -----------------------------------------------------------------------------
def is_blurry(image, threshold=100):
    """
    Checks if an image is blurry using the Laplacian Variance method.
    :param image: Input image (BGR format)
    :param threshold: Blur threshold (higher = more sensitive)
    :return: (True if blurry, Laplacian variance value)
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    variance = laplacian.var()
    # print(variance)
    return variance < threshold, variance

# -----------------------------------------------------------------------------
# detect_specular_reflection(image)
# Detects glare (bright, low-saturation) regions in HSV space, merges small
# bright blobs, and returns a binary glare mask.
#
# Color note (OpenCV HSV ranges): H ∈ [0,179], S ∈ [0,255], V ∈ [0,255].
#   inRange((0,0,220),(180,85,255)) → S ≤ 85, V ≥ 220 (bright/low-sat).
# -----------------------------------------------------------------------------
def detect_specular_reflection(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # Thresholds pick bright, low-saturation pixels likely to be glare
    mask = cv2.inRange(hsv, (0, 0, 220), (180, 85, 255))  # HSV thresholds within H∈[0,179],S∈[0,255],V∈[0,255]

    # Merge/expand glare regions
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    mask = cv2.dilate(mask, kernel, iterations=3)

    # Keep connected components larger than ~30 px
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    final_mask = np.zeros_like(mask)

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area > 30:
            final_mask[labels == i] = 255

    return final_mask

# -----------------------------------------------------------------------------
# Main pipeline that drives everything.
# Main pipeline:
#   - Resize for processing
#   - Light-level check (LAB L-channel) and blur check (Laplacian variance)
#   - Detect specular reflection ratio in HSV
#   - Roughly segment dark components (binary inRange on BGR in this file)
#   - Extract candidate regions, resize them proportionally
#   - For each, threshold in LAB (green-ish range) and count dots
#   - Convert count to temperature and compose visualization (image + mask)
# Returns a dict with temperature, messages, and base64 PNG of the visualization.
#
# Color notes:
#   * LAB thresholds later in this function (commented/reassigned variables) are
#     shown for reference; OpenCV LAB channels L,a,b are all in [0,255].
#   * BGR font color below uses (130,30,219) with each channel ∈ [0,255].
# -----------------------------------------------------------------------------
def run_temperature_analysis(image):
    # image=cv2.imread(r"D:\nextemp\nextempgo\IMG_20250724_133953415.jpg")
    h,w=image.shape[:2]
    image=cv2.resize(image, (round(w/h*800), 800))

    ho,wo=image.shape[:2]
    labimg = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l,a,b = cv2.split(labimg)
    lvald = len(l[(l<50) & (l>20)])*100/h/w
    lvall = len(l[l>200])*100/h/w
    if lvald>30 and lvall<5:
        appstr="Dark room"
    else:
        appstr=""

    # Blur check (threshold=5 is used here; lower threshold → stricter)
    is_blur, blur_value = is_blurry(image, threshold=5)
    if is_blur:
        blur_msg = f"Blurry (Level: {blur_value:.2f})"
        print(f"⚠️ {blur_msg}")
        return {
        "temperature": "N/A",
        "error": "Image is too blurry. Retake image.",
        "blur": blur_msg,
        "image_base64": ""
        }   
    else:
        blur_msg = f"Clear (Level: {blur_value:.2f})"
        print(f"✅ {blur_msg}")

    # Specular reflection ratio
    mask = detect_specular_reflection(image)
    reflection_pixels = np.sum(mask == 255)
    total_pixels = mask.size
    reflection_ratio = round(reflection_pixels / total_pixels*100,1)

    labimg = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    labimg[:, :, 0] = 0

    # LAB color thresholds variants (kept as-is, not used after reassignment):
    # OpenCV LAB channels L,a,b ∈ [0,255]
    lower_lab = np.array([0, 125, 125])   # (not used after reassignment below)
    upper_lab = np.array([0, 135, 135])   # (not used after reassignment below)

    # BGR threshold used for maskc below (each channel ∈ [0,255])
    lower_lab = np.array([0, 0, 0])
    upper_lab = np.array([82, 82, 82])
    maskc = cv2.inRange(image, lower_lab, upper_lab)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(maskc, connectivity=8)
    minx=[stats[i,0] for i in range(1,num_labels)]; miny=[stats[i,1] for i in range(1,num_labels)]
    maxx=[stats[i,0]+stats[i,2] for i in range(1,num_labels)]; maxy=[stats[i,1]+stats[i,3] for i in range(1,num_labels)]
    avals=[stats[i,4] for i in range(1,num_labels)]

    # Build candidate crops and scale them to ~600×125 area while keeping aspect
    imglist=[]
    for i in range(num_labels-1):
        if 500 < avals[i] < 100000:
            fimg=image[miny[i]:maxy[i], minx[i]:maxx[i]]
            h,w=fimg.shape[:2]
            areatot = 600*125
            if h/w>1:
                wf=1; hf=round(h/w)
            else:
                hf=1; wf=round(w/h)
            areaf=hf*wf
            while areaf<areatot:
                if h/w>1:
                    wf+=1; hf+=round(h/w)
                else:
                    hf+=1; wf+=round(w/h)
                areaf=hf*wf
            fimg = cv2.resize(fimg, (wf,hf))
            imglist.append(fimg)

    # Count green dots across candidate crops and build visualization
    green_cntr, combined_output = getinfo(imglist)

    # Convert count to temperature and annotate
    final_temp=round(105.5-green_cntr*0.5,1)
    if final_temp<96.0:
        final_temp="Below 96"
    font = cv2.FONT_HERSHEY_COMPLEX
    font_scale = 0.8
    font_color = (130, 30, 219)   # BGR tuple; channels each ∈ [0,255]
    thickness = 2

    h,w=combined_output.shape[:2]
    wd=round(wo/ho*h)

    if combined_output.shape[0]>combined_output.shape[1]:
        combined_output=cv2.hconcat([cv2.resize(image, (wd,h)), combined_output])
        combined_output = cv2.putText(combined_output, "Temperature:"+f"{final_temp}", (int(w/40), int(h/20)), font, font_scale, font_color, thickness)
    else:
        combined_output=cv2.vconcat([cv2.resize(image, (w,round(h*2))), combined_output])
        combined_output = cv2.putText(combined_output, "Temperature:"+f"{final_temp}", (int(w/40), int(h/15)), font, font_scale, font_color, thickness)

    # Encode to PNG and base64 for transport/storage
    _, img_encoded = cv2.imencode('.png', combined_output)
    img_bytes = img_encoded.tobytes()
    img_base64 = base64.b64encode(img_bytes).decode('utf-8')
    reflection_msg = ""
    
    if appstr!="":
        print(f"⚠️ Dark image detected! Retake image. ({lvald:.2f}% of image)")
        reflection_msg = f"Darkness detected ({lvald:.2f}%)"

    if reflection_ratio>60:
        print(f"⚠️ Reflection detected! Retake image. ({reflection_ratio:.2f}% of image)")
        reflection_msg = f"Reflection detected ({reflection_ratio:.2f}%)"
    print("#####################", reflection_ratio)
    return {
    "temperature": final_temp,
    "error": reflection_msg,
    "blur": blur_msg,
    "image_base64": img_base64
    }

# -----------------------------------------------------------------------------
# Flask route: index()
# POST / : Accepts an uploaded image file, saves it, runs analysis, and returns
# JSON with temperature, notes (error/blur), and a base64-encoded visualization.
# -----------------------------------------------------------------------------
@app.route('/', methods=['POST'])
def index():
    if 'file' not in request.files or not request.files['file']:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    filename = secure_filename(file.filename)
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(file_path)
    image = cv2.imread(file_path)
    
    if image is None:
        return jsonify({'error': 'Could not read image'}), 400

    result = run_temperature_analysis(image)
    return jsonify(result)

# -----------------------------------------------------------------------------
# Flask route: ping()
# GET /ping : Simple health-check endpoint for readiness/liveness probes.
# -----------------------------------------------------------------------------
@app.route('/ping', methods=['GET'])
def ping():
    return jsonify({'status': 'running', 'message': 'Server is up'}), 200

if __name__ == '__main__':
    if RUN_MODE == "flask":
        app.run(host='0.0.0.0', port=5002, debug=True, threaded=True)

    elif RUN_MODE == "batch":
        Tk().withdraw()
        rawp = filedialog.askdirectory(title="Select Folder with Images")
        #allf = os.listdir(rawp)
        supported_ext = ('.png', '.jpg', '.jpeg', '.bmp', '.BMP')
        allf = [f for f in os.listdir(rawp) if f.lower().endswith(supported_ext)]

        for fl in allf:
            pathin = os.path.join(rawp, fl)
            image = cv2.imread(pathin)
            if image is None:
                print(f"Skipping {fl} (could not read image)")
                continue

            print(fl)
            result = run_temperature_analysis(image)

            # ✅ Skip and notify if Next Temp not detected
            if 'Next Temp not detected' in result.get('log', ''):
                print(f"{fl} ⚠️ Next Temp not detected. Retake image.")
                continue

            # ✅ Skip and notify if too much reflection
            if result is None or 'Reflection detected' in result.get('error', ''):
                print(f"{fl} ⚠️ Image is reflective. Retake image.")
                continue

            # ✅ Log result
            print(f"{fl} ➤ Temp: {result['temperature']} | Error: {result['error']} | Blur: {result['blur']}")

            # ✅ Save output image
            img_output_path = os.path.join("outputs", f"{os.path.splitext(fl)[0]}_output.png")
            if not os.path.exists("outputs"):
                os.makedirs("outputs")

            # print("#########################", result["image_base64"])
            if result["image_base64"] != "":
                with open(img_output_path, "wb") as f:
                    f.write(base64.b64decode(result["image_base64"]))
