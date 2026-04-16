# 🧠 MiniDrive-X Project Plan

## 项目名称
MiniDrive-X: Explainable Multimodal Driving with Fine-Tuning, RL, and Multi-Agent Reasoning

---

## 🎯 一句话总结（面试用）
I built a multimodal driving decision system using PyTorch, combining visual input, vehicle state, and optional language instructions. The model is trained with imitation learning, enhanced with fine-tuning, extended with explainability methods, and further explored with reinforcement learning and a multi-agent decision pipeline.

---

## 🧱 项目整体结构（5层）
Layer 1 → Layer 2 → Layer 3 → Layer 4 → Layer 5  
（必须按顺序，不能跳）

---

## 🧩 Layer 1：核心模型（必须完全掌握）

### 🎯 目标
做一个最基础但完整的自动驾驶决策模型

### 📥 输入
- 图像（前视摄像头）
- 车辆状态（速度、方向）

### 📤 输出
分类：
- left / right / straight / brake  
或回归：
- steer / throttle  

### 🧠 模型结构
Image → CNN → feature  
State → MLP → feature  
→ concat → MLP → action  

### 📚 知识点
- Dataset / DataLoader  
- model.forward  
- loss（CrossEntropy / MSE）  
- optimizer（Adam）  
- train / val loop  
- GPU（cuda）  

### 📊 必须做
- loss曲线  
- accuracy / error  
- 预测案例分析  

---

## 🔍 Layer 2：XAI（解释性）

### 方法
- Grad-CAM  
- Feature Ablation  

### 输出
- 热力图  
- 模态贡献分析  

---

## 🧠 Layer 3：微调 + 类大模型能力

### 内容
- ResNet / ViT（预训练）
- freeze / partial / full fine-tune  

### 面试表达
I worked with pretrained models and performed fine-tuning under different strategies.

---

## 🤖 Layer 4：强化学习（轻量）

### 方法
- imitation learning  
- reward-based refinement  

---

## 🧩 Layer 5：多智能体

### Agent设计
- Perception Agent  
- Policy Agent  
- Safety Agent  
- Explainability Agent  

---

## 📦 额外能力

### 数据
- 数据清洗 / augmentation  

### 评估
- accuracy / error  
- failure cases  

### 工程
- 显存 / batch size  
- checkpoint  
- inference  

---

## 💻 设备适配

✔️ 可以做：
- ResNet / ViT 微调  
- 多模态  
- XAI  
- 小型 RL  

❌ 不建议：
- 从零训练大模型  
- 超重仿真  

---

## 🧭 原则

1. 一层一层来  
2. 每一层必须能讲  
3. 每一层要有对比  
4. 主线只有一个（多模态驾驶决策）  

---

## 🧠 最终能力

- PyTorch训练  
- 微调  
- 多模态  
- 自动驾驶  
- XAI  
- RL基础  
- 多智能体  
- 工程能力  
- 大模型理解  
