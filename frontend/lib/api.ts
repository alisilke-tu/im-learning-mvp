// lib/api.ts — typed API client for the FastAPI backend

import type {
  ExploreResponse,
  LearnerProfile,
  LearningPlanResponse,
  ResolvedTopic,
  SessionResponse,
  UnitResponse,
  UserResponse,
  PlanSection,
  DifficultyHint,
} from "./types";

const BASE_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

async function request<T>(
  path: string,
  options: RequestInit = {}
): Promise<T> {
  const res = await fetch(`${BASE_URL}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    const text = await res.text().catch(() => res.statusText);
    throw new Error(`API ${res.status}: ${text}`);
  }
  return res.json() as Promise<T>;
}

// ── Users ──────────────────────────────────────────────────────────────────

export async function createUser(displayName?: string): Promise<UserResponse> {
  return request<UserResponse>("/users", {
    method: "POST",
    body: JSON.stringify({ display_name: displayName ?? null }),
  });
}

// ── Profiles ───────────────────────────────────────────────────────────────

export async function saveProfile(
  userId: string,
  profile: LearnerProfile
): Promise<void> {
  await request(`/users/${userId}/profile`, {
    method: "POST",
    body: JSON.stringify(profile),
  });
}

// ── Sessions ───────────────────────────────────────────────────────────────

export async function createSession(
  userId: string,
  profile: LearnerProfile
): Promise<SessionResponse> {
  return request<SessionResponse>(`/users/${userId}/sessions`, {
    method: "POST",
    body: JSON.stringify(profile),
  });
}

export async function validateSession(sessionId: string): Promise<boolean> {
  try {
    await request(`/sessions/${sessionId}/resolve`);
    return true;
  } catch {
    return false;
  }
}

// ── Topic Explorer ─────────────────────────────────────────────────────────

export async function exploreTopic(
  sessionId: string,
  message: string
): Promise<ExploreResponse> {
  return request<ExploreResponse>("/topic/explore", {
    method: "POST",
    body: JSON.stringify({ session_id: sessionId, message }),
  });
}

// ── Learning Plan ──────────────────────────────────────────────────────────

export async function generateLearningPlan(
  sessionId: string,
  topic: ResolvedTopic
): Promise<LearningPlanResponse> {
  return request<LearningPlanResponse>("/learning/plan", {
    method: "POST",
    body: JSON.stringify({ session_id: sessionId, topic }),
  });
}

// ── Learning Unit ──────────────────────────────────────────────────────────

export async function generateLearningUnit(
  sessionId: string,
  section: PlanSection,
  difficultyHint?: DifficultyHint
): Promise<UnitResponse> {
  return request<UnitResponse>("/learning/unit", {
    method: "POST",
    body: JSON.stringify({
      session_id: sessionId,
      section,
      difficulty_hint: difficultyHint ?? null,
    }),
  });
}
