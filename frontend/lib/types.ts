// ── Learner profile enums ──────────────────────────────────────────────────

export type LearningGoal = "overview" | "practical" | "decision" | "mastery";
export type PriorKnowledge = "beginner" | "intermediate" | "advanced" | "expert";
export type LearningMode = "reading" | "visual" | "interactive" | "examples";
export type TimeBudget = "micro" | "short" | "medium" | "deep";
export type DifficultyHint = "simplify" | "deepen";

// ── API request/response types ─────────────────────────────────────────────

export interface UserResponse {
  user_id: string;
  display_name: string | null;
  created_at: string;
  updated_at: string;
}

export interface ProfileUpsertRequest {
  learning_goal?: LearningGoal;
  prior_knowledge?: PriorKnowledge;
  learning_mode?: LearningMode;
  time_budget?: TimeBudget;
}

export interface SessionCreateRequest {
  topic?: string;
  learning_goal?: LearningGoal;
  prior_knowledge?: PriorKnowledge;
  learning_mode?: LearningMode;
  time_budget?: TimeBudget;
}

export interface SessionResponse {
  session_id: string;
  user_id: string;
  topic: string | null;
  learning_goal: LearningGoal | null;
  prior_knowledge: PriorKnowledge | null;
  learning_mode: LearningMode | null;
  time_budget: TimeBudget | null;
  created_at: string;
  expires_at: string;
}

export interface ResolvedProfileResponse {
  learning_goal: LearningGoal | null;
  prior_knowledge: PriorKnowledge | null;
  learning_mode: LearningMode | null;
  time_budget: TimeBudget | null;
  source_learning_goal: "session" | "profile" | "unset";
  source_prior_knowledge: "session" | "profile" | "unset";
  source_learning_mode: "session" | "profile" | "unset";
  source_time_budget: "session" | "profile" | "unset";
}

// ── Topic Explorer ─────────────────────────────────────────────────────────

export interface ClarificationOption {
  label: string;
  value: string;
}

export interface ResolvedTopic {
  domain: string;
  focus: string | null;
  scope: string | null;
}

export interface ClarificationResponse {
  status: "clarification_needed";
  question: string;
  options: ClarificationOption[];
}

export interface TopicResolvedResponse {
  status: "topic_resolved";
  topic: ResolvedTopic;
}

export interface TopicNotCoveredResponse {
  status: "topic_not_covered";
  message: string;
  suggestions: string[];
}

export type ExploreResponse =
  | ClarificationResponse
  | TopicResolvedResponse
  | TopicNotCoveredResponse;

// ── Learning Plan ──────────────────────────────────────────────────────────

export type SectionType =
  | "concept"
  | "visual"
  | "example"
  | "deep_dive"
  | "quiz"
  | "definition";

export interface PlanSection {
  id: string;
  type: SectionType;
  title: string;
  module_refs: string[];
  image_refs: string[] | null;
  estimated_time: number;
}

export interface LearningPlanResponse {
  course_title: string;
  learning_goal: string;
  sections: PlanSection[];
}

// ── Learning Unit ──────────────────────────────────────────────────────────

export interface ImageContent {
  image_id: string;
  caption: string | null;
  explanation: string;
}

export interface Interaction {
  type: string;
  term: string;
  explanation: string;
}

export interface QuizQuestion {
  question: string;
  options: string[];
  correct_index: number;
  explanation: string;
}

export interface SectionContent {
  text: string | null;
  bullets: string[] | null;
  images: ImageContent[] | null;
  interactions: Interaction[] | null;
  quiz_questions: QuizQuestion[] | null;
}

export interface UnitResponse {
  section_id: string;
  type: SectionType;
  content: SectionContent;
}

// ── Local app state ────────────────────────────────────────────────────────

export interface LearnerProfile {
  learning_goal: LearningGoal;
  prior_knowledge: PriorKnowledge;
  learning_mode: LearningMode;
  time_budget: TimeBudget;
}
