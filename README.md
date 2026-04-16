# MiniDrive-X — Layer 1 (Perception with Deformable DETR)

Layer 1 of:

**MiniDrive-X: Explainable Multimodal Driving with Fine-Tuning, RL, and Multi-Agent Reasoning**

---

## 1. Goal

Build a **transformer-based perception pipeline** using **Deformable DETR** on the **nuScenes dataset**.

---

## 2. Task

**Input:** Image (front camera)  
**Output:** Object detection (bounding boxes + classes)

---

## 3. Why Deformable DETR

- Transformer-based (attention, queries)
- Faster convergence than DETR
- Multi-scale feature support
- Better small object detection

---

## 4. Dataset

**nuScenes v1.0-mini**

Required structure:

```
data/
├── maps/
├── samples/
├── sweeps/
├── v1.0-mini/
```

---

## 5. Project Structure

```
MiniDrive-X/
├── data/
├── src/
│   ├── dataset/nuscenes_loader.py
│   ├── models/detr_model.py
│   ├── train.py
│   ├── eval.py
│   └── visualize.py
├── outputs/
├── README.md
```

---

## 6. Model

```
image → CNN → Transformer → object queries → bounding boxes
```

---

## 7. What I implement

- dataset loader
- training loop
- evaluation
- visualization

---

## 8. What I reuse

- pretrained Deformable DETR

---

## 9. Output

- bounding boxes
- object labels

---

## 10. Next Steps

1. Implement dataset loader  
2. Visualize bounding boxes  
3. Run inference  

---

## 11. Interview Summary

> I built a transformer-based perception system using Deformable DETR on nuScenes, serving as the foundation for XAI, multimodal reasoning, and decision-making.
