# AthleteRise – AI-Powered Cricket Analytics

## Project: Real-Time Cover Drive Analysis

**Objective:**  
Analyze a cricket player's cover drive from full video in real-time using pose estimation, generate live overlays, compute biomechanical metrics, and output a final shot evaluation.

---

## 📁 Project Structure


---

## ⚙️ Setup Instructions

1. **Clone the repository / Download files**  

2. **Install Python 3.10.x (64-bit)**  
   - Download: [Python 3.10.15](https://www.python.org/downloads/release/python-3100/)  
   - Tick **Add Python to PATH** during installation

3. **Create and activate virtual environment**  
```powershell
py -3.10 -m venv venv310
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv310\Scripts\Activate.ps1

#Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

#How to Run
python cover_drive_analysis_realtime.py --input "input_video.mp4" --width 720 --normalize_fps 30

#Output:
Annotated video saved in /output/annotated_video.mp4
Shot evaluation saved in /output/evaluation.json