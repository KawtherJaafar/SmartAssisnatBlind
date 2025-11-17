import cv2
import time
from ultralytics import YOLO
import pyttsx3
from collections import Counter

# تحميل الموديل
print("Loading YOLO model...")
model = YOLO("yolov8n.pt")
model.to('cpu')

# تهيئة الصوت
engine = pyttsx3.init()
engine.setProperty('rate', 150)

# فتح الكاميرا
cap = cv2.VideoCapture(1)

# التحقق من فتح الكاميرا بنجاح
if not cap.isOpened():
    print("Error: Cannot open camera")
    exit()

# متغيرات التتبع
last_said = ""
last_detection_time = time.time()
detection_interval = 1.0  # ثانية واحدة بين كل كشف

print("Starting detection... Press 'q' to quit")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Cannot read frame")
            break
        
        # عرض الصورة الحية
        cv2.imshow('Object Detection', frame)
        
        # تحليل الصورة كل ثانية فقط
        current_time = time.time()
        if current_time - last_detection_time >= detection_interval:
            # تحليل الصورة بالـ YOLO
            results = model(frame, verbose=False)
            names = results[0].names
            detected = []
            
            # جمع جميع الكائنات المكتشفة
            for box in results[0].boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                
                # فقط الكائنات بثقة أعلى من 50%
                if conf > 0.5:
                    label = names[cls]
                    detected.append(label)
            
            # نطق النتائج فقط إذا في شي جديد
            if detected:
                # عد الكائنات المتكررة
                counted = Counter(detected)
                text_parts = []
                
                for obj, count in counted.items():
                    if count > 1:
                        text_parts.append(f"{count} {obj}s")
                    else:
                        text_parts.append(obj)
                
                text = ", ".join(text_parts)
                
                if text != last_said:
                    print(f"Detected: {text}")
                    # إعادة تهيئة المحرك الصوتي لضمان عمله بشكل صحيح
                    try:
                        engine.stop()
                        del engine
                    except:
                        pass
                    
                    engine = pyttsx3.init()
                    engine.setProperty('rate', 150)
                    
                    # نطق كل الجملة مرة وحدة
                    full_sentence = f"I see {text}"
                    engine.say(full_sentence)
                    engine.runAndWait()
                    last_said = text
            else:
                # إذا لم يتم اكتشاف شيء، نعيد تعيين آخر نص منطوق
                if last_said != "":
                    last_said = ""
                    print("Nothing detected")
            
            last_detection_time = current_time
        
        # للخروج اضغط q
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Exiting...")
            break

except KeyboardInterrupt:
    print("\nInterrupted by user")

except Exception as e:
    print(f"Error: {e}")

finally:
    # تحرير الموارد
    cap.release()
    cv2.destroyAllWindows()
    engine.stop()
    print("Resources released successfully")