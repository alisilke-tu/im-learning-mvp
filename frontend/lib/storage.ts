// lib/storage.ts — localStorage helpers with safe SSR handling

import type { LearnerProfile, LearningPlanResponse, ResolvedTopic } from "./types";

const keys = {
  userId: "im_user_id",
  sessionId: "im_session_id",
  profile: "im_profile",
  resolvedTopic: "im_resolved_topic",
  learningPlan: "im_learning_plan",
} as const;

function safeGet(key: string): string | null {
  if (typeof window === "undefined") return null;
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function safeSet(key: string, value: string): void {
  if (typeof window === "undefined") return;
  try {
    localStorage.setItem(key, value);
  } catch {}
}

function safeRemove(key: string): void {
  if (typeof window === "undefined") return;
  try {
    localStorage.removeItem(key);
  } catch {}
}

export const storage = {
  getUserId: () => safeGet(keys.userId),
  setUserId: (id: string) => safeSet(keys.userId, id),

  getSessionId: () => safeGet(keys.sessionId),
  setSessionId: (id: string) => safeSet(keys.sessionId, id),

  getProfile: (): LearnerProfile | null => {
    const raw = safeGet(keys.profile);
    if (!raw) return null;
    try { return JSON.parse(raw); } catch { return null; }
  },
  setProfile: (p: LearnerProfile) => safeSet(keys.profile, JSON.stringify(p)),

  getResolvedTopic: (): ResolvedTopic | null => {
    const raw = safeGet(keys.resolvedTopic);
    if (!raw) return null;
    try { return JSON.parse(raw); } catch { return null; }
  },
  setResolvedTopic: (t: ResolvedTopic) => safeSet(keys.resolvedTopic, JSON.stringify(t)),

  getLearningPlan: (): LearningPlanResponse | null => {
    const raw = safeGet(keys.learningPlan);
    if (!raw) return null;
    try { return JSON.parse(raw); } catch { return null; }
  },
  setLearningPlan: (plan: LearningPlanResponse) =>
    safeSet(keys.learningPlan, JSON.stringify(plan)),

  clearAll: () => Object.values(keys).forEach(safeRemove),
};
