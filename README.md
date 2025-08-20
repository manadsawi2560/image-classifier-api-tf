# Image Classification API (Flask + TensorFlow/Keras)

โปรเจกต์นี้เป็น REST API สำหรับทำนายภาพด้วยโมเดล **EfficientNetB0 (pretrained on ImageNet)** 
และมี frontend แบบง่าย (HTML/JS) ให้ทดลองใช้งานได้ทันที

---

## ✨ Features
- Endpoint `/predict` รองรับ:
  - `multipart/form-data` (key: `file`) สำหรับอัปโหลดภาพ
  - JSON `{ "image_base64": "<...>" }` สำหรับส่งเป็น Base64
- ส่งคืนผลลัพธ์ top-k predictions (label + score + imagenet_id)
- Frontend (`index.html`) อัปโหลดภาพ → ดูผลทำนายได้ทันที
- รองรับการปรับแต่งโมเดลภายหลัง (fine-tune / custom classes)

---

## 📂 โครงสร้างโปรเจกต์
```plaintext
image-classifier-api-tf/
├─ app.py # Flask API
├─ inference.py # โหลดโมเดล + preprocess + predict
├─ requirements.txt # dependencies
├─ index.html # frontend แบบง่าย
└─ README.md # คู่มือใช้งาน 
```

---

## ⚙️ การติดตั้งและใช้งาน (Local)

### 1) เตรียมสภาพแวดล้อม
```bash
# สร้าง virtual environment (แนะนำ)
```bash
python -m venv .venv
source .venv/bin/activate      # (Linux/Mac)
.venv\Scripts\activate         # (Windows PowerShell)
```
# ติดตั้ง dependencies
```bash
pip install -r requirements.txt
```
### 2) รันเซิร์ฟเวอร์
```bash
python app.py
```
API จะรันที่ http://localhost:8000

### 3) เปิด index.html หลังจากรัน app.py

![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)