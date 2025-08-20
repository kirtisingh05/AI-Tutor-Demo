"""
AI Tutor: semi-supervised learner + adaptive RL policy
------------------------------------------------------
• Python ≥3.9, scikit-learn, gymnasium, numpy, pandas
• Handles new (unlabelled) students on the fly
• Trains once, then adapts continuously per student
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.semi_supervised import LabelSpreading   # SSL core
from sklearn.preprocessing  import StandardScaler
import gymnasium as gym                                 # RL core
from gymnasium import spaces
import random, itertools, warnings

warnings.filterwarnings("ignore")

# ----------------------------------------------------
# 1.  Data model: each row = one interaction
# ----------------------------------------------------
# Required columns (others allowed):
#  - student_id      : hash / int
#  - concept_id      : curriculum concept tag
#  - difficulty      : integer 1–5
#  - correct         : 1 if answer correct else 0
#  - mastery_label   : optional {0,1}; NaN if unlabelled

# Example tiny seed set -------------------------------------------------
seed = pd.DataFrame({
    "student_id":[1,1,2,2,3,3,3,4,4],
    "concept_id":[101,102,101,103,101,102,104,101,104],
    "difficulty" :[1,2,1,3,2,2,3,1,3],
    "correct"    :[1,0,1,0,1,0,1,1,0],
    # only half labelled
    "mastery_label":[1,np.nan,1,np.nan,1,np.nan,1,0,np.nan]
})

# ----------------------------------------------------
# 2.  Semi-Supervised Knowledge-State Estimator
# ----------------------------------------------------
class KnowledgeEstimator:
    """Predict mastery for every (student,concept) even when labels sparse."""
    def __init__(self):
        self.scaler = StandardScaler()
        self.model  = LabelSpreading(kernel='rbf', alpha=0.3, n_neighbors=7)

    def _vectorise(self, df:pd.DataFrame)->np.ndarray:
        X = df[["difficulty","correct"]].values
        return self.scaler.transform(X) if hasattr(self.scaler,"mean_") else self.scaler.fit_transform(X)

    def fit(self, df:pd.DataFrame):
        feats = self._vectorise(df)
        labels = df["mastery_label"].fillna(-1).values.astype(int)  # −1 => unlabelled
        self.model.fit(feats, labels)                               # SSL magic
        return self

    def predict(self, df:pd.DataFrame)->np.ndarray:
        feats = self._vectorise(df)
        return self.model.predict_proba(feats)[:,1]                 # P(mastery)

# ----------------------------------------------------
# 3.  RL Environment: personalised difficulty control
# ----------------------------------------------------
class TutorEnv(gym.Env):
    """
    State  : [p_mastery, last_difficulty]
    Action : choose new difficulty level {1..5}
    Reward : +1   if correct & appropriately challenging
             +0.5 if correct but too easy
             −1   if incorrect
    Episode: per student/concept until mastery ≥0.9
    """
    metadata = {"render_modes": []}
    def __init__(self, student_df:pd.DataFrame, estimator:KnowledgeEstimator):
        super().__init__()
        self.df = student_df.copy()
        self.est = estimator
        self.action_space = spaces.Discrete(5)              # difficulty 1-5
        self.observation_space = spaces.Box(low=0, high=1, shape=(2,))
        self.reset()

    def _obs(self):
        return np.array([self.p_mastery, self.last_difficulty/5.0], dtype=np.float32)

    def step(self, action:int):
        diff = action+1
        # simulate student response: harder ⇒ lower accuracy when weak
        p_correct = self.p_mastery - 0.1*(diff-3)
        correct   = 1 if random.random() < max(min(p_correct,0.95),0.05) else 0
        reward    = (1 if correct and abs(diff-3)<=1 else
                     0.5 if correct else -1)

        # update mastery using Bayesian style delta
        self.p_mastery = min(max(self.p_mastery + 0.15*correct - 0.05*(1-correct),0),1)
        self.last_difficulty = diff
        terminated = bool(self.p_mastery >= 0.9 or self.steps >= 20)
        truncated  = False
        info = {"correct":correct}
        self.steps +=1
        return self._obs(), reward, terminated, truncated, info

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.p_mastery       = float(self.est.predict(self.df.tail(1))[0])  # latest estimate
        self.last_difficulty = int(self.df.tail(1)["difficulty"].values)
        self.steps           = 0
        return self._obs(), {}

# ----------------------------------------------------
# 4.  Q-Learning Tutor Agent
# ----------------------------------------------------
class QAgent:
    def __init__(self, lr=0.3, gamma=0.8, eps=0.2):
        self.Q     = {}                         # {(state_bin,action):value}
        self.lr    = lr
        self.gamma = gamma
        self.eps   = eps

    @staticmethod
    def discretise(obs, bins=(10,5)):
        return tuple(int(min(b-1,obs[i]*b)) for i,b in enumerate(bins))

    def policy(self, state):
        if random.random()<self.eps:
            return random.randint(0,4)
        qs = [self.Q.get((state,a),0) for a in range(5)]
        return int(np.argmax(qs))

    def update(self, s, a, r, s2):
        max_q = max(self.Q.get((s2,aa),0) for aa in range(5))
        old_q = self.Q.get((s,a),0)
        self.Q[(s,a)] = old_q + self.lr*(r + self.gamma*max_q - old_q)

# ----------------------------------------------------
# 5.  End-to-End training loop (offline + online)
# ----------------------------------------------------
def train_tutor(full_df:pd.DataFrame, n_epochs:int=2000)->tuple[KnowledgeEstimator,QAgent]:
    est   = KnowledgeEstimator().fit(full_df)
    agent = QAgent()
    for _ in range(n_epochs):
        # pick random student-concept history
        sid,cid = random.choice(full_df[["student_id","concept_id"]].drop_duplicates().values)
        hist    = full_df[(full_df.student_id==sid)&(full_df.concept_id==cid)]
        env     = TutorEnv(hist, est)
        obs,_   = env.reset()
        s = QAgent.discretise(obs)
        done=False
        while not done:
            a = agent.policy(s)
            obs2, rew, done,_,_ = env.step(a)
            s2 = QAgent.discretise(obs2)
            agent.update(s,a,rew,s2)
            s = s2
    return est, agent

# ----------------------------------------------------
# 6.  Live classroom interface
# ----------------------------------------------------
class AITutor:
    def __init__(self, seed_df=seed):
        self.data  = seed_df.copy()
        self.est, self.agent = train_tutor(self.data)

    def add_interaction(self, student_id:int, concept_id:int,
                        difficulty:int, correct:int, mastery_label:float|None=None):
        self.data.loc[len(self.data)] = [student_id, concept_id,
                                         difficulty, correct, mastery_label]
        # retrain agent and estimator after each new interaction for dynamic adaptation
        self.est, self.agent = train_tutor(self.data)

    def next_question(self, student_id:int, concept_id:int)->dict:
        df_sc = self.data[(self.data.student_id==student_id)&
                          (self.data.concept_id==concept_id)]
        if df_sc.empty:            # cold start → assume baseline
            p_est = 0.4
            last_difficulty=1
        else:
            p_est = float(self.est.predict(df_sc.tail(1))[0])
            last_difficulty = int(df_sc.tail(1)["difficulty"].values)
        state = QAgent.discretise(np.array([p_est,last_difficulty/5]))
        action = self.agent.policy(state)
        return {"recommended_difficulty":action+1,
                "estimated_mastery":round(p_est,2)}

# ----------------------------------------------------
# 7.  Demo: dynamic use ──────────────────────────────
if __name__ == "__main__":
    tutor = AITutor(seed)        # offline fit

    # New lesson – student 5, concept 101
    suggestion = tutor.next_question(5,101)
    print("🔮 Recommendation:", suggestion)

    # Suppose we administered diff-3 and student answered correctly
    tutor.add_interaction(student_id=5, concept_id=101,
                          difficulty=suggestion["recommended_difficulty"],
                          correct=1)

    # Ask again – difficulty should rise
    print("🔮 Next:", tutor.next_question(5,101))
