"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import { createUser, saveProfile, createSession } from "@/lib/api";
import { storage } from "@/lib/storage";
import type { LearnerProfile, LearningGoal, PriorKnowledge, LearningMode, TimeBudget } from "@/lib/types";

// ── Question config ────────────────────────────────────────────────────────

const QUESTIONS: {
  key: keyof LearnerProfile;
  question: string;
  options: { value: string; label: string; description: string }[];
}[] = [
  {
    key: "learning_goal",
    question: "Was möchtest du erreichen?",
    options: [
      { value: "overview", label: "Überblick", description: "Ich möchte ein breites Verständnis bekommen." },
      { value: "practical", label: "Anwenden", description: "Ich möchte das Konzept in der Praxis einsetzen." },
      { value: "decision", label: "Entscheiden", description: "Ich möchte Vor- und Nachteile abwägen können." },
      { value: "mastery", label: "Meistern", description: "Ich möchte das Thema tiefgehend verstehen." },
    ],
  },
  {
    key: "prior_knowledge",
    question: "Wie gut kennst du dich bereits aus?",
    options: [
      { value: "beginner", label: "Einsteiger", description: "Das Thema ist neu für mich." },
      { value: "intermediate", label: "Fortgeschritten", description: "Ich kenne die Grundlagen." },
      { value: "advanced", label: "Erfahren", description: "Ich bin gut informiert." },
      { value: "expert", label: "Experte", description: "Ich kenne das Thema sehr gut." },
    ],
  },
  {
    key: "learning_mode",
    question: "Wie lernst du am liebsten?",
    options: [
      { value: "reading", label: "Lesen", description: "Strukturierte Texte und Erklärungen." },
      { value: "visual", label: "Visuell", description: "Diagramme und Abbildungen." },
      { value: "interactive", label: "Interaktiv", description: "Quizfragen und Verständnisaufgaben." },
      { value: "examples", label: "Beispiele", description: "Konkrete Praxisbeispiele und Fallstudien." },
    ],
  },
  {
    key: "time_budget",
    question: "Wie viel Zeit möchtest du investieren?",
    options: [
      { value: "micro", label: "5–10 Min", description: "Schneller Einstieg ins Thema." },
      { value: "short", label: "15–30 Min", description: "Kompakter Kurs mit Kernkonzepten." },
      { value: "medium", label: "45–60 Min", description: "Ausführlicher Kurs." },
      { value: "deep", label: "Vertiefend", description: "Vollständiger Lernpfad in die Tiefe." },
    ],
  },
];

// ── Component ──────────────────────────────────────────────────────────────

export default function OnboardingPage() {
  const router = useRouter();
  const [step, setStep] = useState(0);
  const [answers, setAnswers] = useState<Partial<LearnerProfile>>({});
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const current = QUESTIONS[step];

  function selectAnswer(value: string) {
    setAnswers((prev) => ({ ...prev, [current.key]: value }));
  }

  const selected = answers[current.key];

  async function handleContinue() {
    if (!selected) return;

    if (step < QUESTIONS.length - 1) {
      setStep((s) => s + 1);
      return;
    }

    // Last step — submit
    const profile = answers as LearnerProfile;
    setLoading(true);
    setError(null);

    try {
      let userId = storage.getUserId();

      // Create user if no existing id
      if (!userId) {
        const user = await createUser();
        userId = user.user_id;
        storage.setUserId(userId);
      }

      await saveProfile(userId, profile);
      const session = await createSession(userId, profile);

      storage.setProfile(profile);
      storage.setSessionId(session.session_id);

      router.push("/topic");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Fehler beim Speichern. Bitte erneut versuchen.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="min-h-screen bg-gray-50 flex items-center justify-center p-4">
      <div className="w-full max-w-xl">
        {/* Progress */}
        <div className="flex gap-1.5 mb-8">
          {QUESTIONS.map((_, i) => (
            <div
              key={i}
              className={`h-1.5 flex-1 rounded-full transition-colors ${
                i <= step ? "bg-blue-500" : "bg-gray-200"
              }`}
            />
          ))}
        </div>

        {/* Question */}
        <h1 className="text-2xl font-semibold text-gray-900 mb-2">
          Lernprofil einrichten
        </h1>
        <p className="text-lg text-gray-600 mb-6">{current.question}</p>

        {/* Options */}
        <div className="grid grid-cols-1 gap-3 mb-8">
          {current.options.map((opt) => (
            <button
              key={opt.value}
              onClick={() => selectAnswer(opt.value)}
              className={`text-left p-4 rounded-xl border-2 transition-all ${
                selected === opt.value
                  ? "border-blue-500 bg-blue-50"
                  : "border-gray-200 bg-white hover:border-gray-300 hover:bg-gray-50"
              }`}
            >
              <div className="font-medium text-gray-900">{opt.label}</div>
              <div className="text-sm text-gray-500 mt-0.5">{opt.description}</div>
            </button>
          ))}
        </div>

        {/* Error */}
        {error && (
          <p className="text-red-600 text-sm mb-4 p-3 bg-red-50 rounded-lg">{error}</p>
        )}

        {/* Continue button */}
        <button
          onClick={handleContinue}
          disabled={!selected || loading}
          className="w-full py-3 px-6 bg-blue-600 text-white font-medium rounded-xl disabled:opacity-40 disabled:cursor-not-allowed hover:bg-blue-700 transition-colors"
        >
          {loading
            ? "Wird gespeichert…"
            : step < QUESTIONS.length - 1
            ? "Weiter"
            : "Kurs starten"}
        </button>
      </div>
    </div>
  );
}
