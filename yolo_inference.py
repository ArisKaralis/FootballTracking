from ultralytics import YOLO

model = YOLO('models/best.pt')

results = model.predict('input-videos/world_cup_test.mov', save=True)
print(results[0])
print("====================================")
for box in results[0].boxes:
    print(box)
    