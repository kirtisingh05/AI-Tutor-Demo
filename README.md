# AI Tutor System Description & README

## **Short Description**

An **intelligent tutoring system** that combines Semi-Supervised Learning and Reinforcement Learning to provide personalized education when only half the student data is labeled. The system uses **Label Spreading** to estimate student mastery from sparse labels and **Q-Learning** to adaptively adjust question difficulty, creating a real-time personalized learning experience.

## **Key Components**

- **Semi-Supervised Learning**: Label Spreading algorithm handles partially labeled data (50% labels)
- **Reinforcement Learning**: Q-Learning agent adapts difficulty based on student performance  
- **Dynamic I/O**: Real-time processing of new students and responses
- **Classroom Ready**: Designed for actual educational deployment

## **Installation & Usage**

```bash
# Install dependencies
pip install numpy pandas scikit-learn gymnasium

# Run the system
python ai_tutor.py
```

## **Real-World Application**

1. Teacher uploads historical data (only 50% needs mastery labels)
2. System trains SSL + RL models offline
3. During lessons, provides difficulty recommendations per student
4. Continuously adapts as students answer questions
5. Handles new students immediately (cold start capability)

The system addresses the practical challenge of expensive labeling in education while maintaining high-quality personalized recommendations through the synergy of semi-supervised knowledge estimation and reinforcement-driven adaptivity.

[1] https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/images/63054284/b854219b-34a2-4d39-a687-6629511b0a6e/image.jpg
