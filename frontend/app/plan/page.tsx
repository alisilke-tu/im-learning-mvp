"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { generateLearningUnit, validateSession } from "@/lib/api";
import { storage } from "@/lib/storage";
import type { LearningPlanResponse, PlanSection, DifficultyHint } from "@/lib/types";

const TYPE_LABELS: Record<string, string> = {
  concept: "Konzept",
  visual: "Visuell",
  example: "Beispiel",
  deep_dive: "Vertiefung",
  quiz: "Quiz",
  definition: "Definition",
};

const TYPE_COLORS: Record<string, string> = {
  concept: "bg-blue-100 text-blue-700",
  visual: "bg-purple-100 text-purple-700",
  example: "bg-green-100 text-green-700",
  deep_dive: "bg-orange-100 text-orange-700",
  quiz: "bg-yellow-100 text-yellow-700",
  definition: "bg-gray-100 text-gray-700",
};

export default function PlanPage() {
  const router = useRouter();
  const [plan, setPlan] = useState<LearningPlanResponse | null>(null);
  const [loadingSection, setLoadingSection] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    async function init() {
      const sessionId = storage.getSessionId();
      if (!sessionId) {
        router.push("/onboarding");
        return;
      }

      const valid = await validateSession(sessionId);
      if (!valid) {
        storage.clearAll();
        router.push("/onboarding");
        return;
      }

      const stored = storage.getLearningPlan();
      if (!stored) {
        router.push("/topic");
        return;
      }
      setPlan(stored);
    }
    init();
  }, [router]);

  async function openSection(section: PlanSection) {
    const sessionId = storage.getSessionId();
    if (!sessionId || loadingSection) return;

    setLoadingSection(section.id);
    setError(null);

    try {
      const unit = await generateLearningUnit(sessionId, section);
      // Store unit in sessionStorage keyed by section id
      sessionStorage.setItem(`unit_${section.id}`, JSON.stringify(unit));
      router.push(`/course/${section.id}`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "";
      // Session expired (backend restarted) — clear state and re-onboard
      if (msg.includes("404") || msg.includes("not found") || msg.includes("expired")) {
        storage.clearAll();
        router.push("/onboarding");
        return;
      }
      setError(msg || "Fehler beim Laden des Abschnitts.");
      setLoadingSection(null);
    }
  }

  if (!plan) return null;

  return (
    <div className="min-h-screen bg-gray-50">
      {/* Header */}
      <header className="bg-white border-b border-gray-200 px-4 py-4">
        <div className="max-w-2xl mx-auto">
          <button
            onClick={() => router.push("/topic")}
            className="text-sm text-gray-500 hover:text-gray-700 mb-2 flex items-center gap-1"
          >
            ← Thema ändern
          </button>
          <h1 className="text-xl font-semibold text-gray-900">{plan.course_title}</h1>
          <div className="flex items-center gap-4 mt-1">
            <span className="text-sm text-gray-500">{plan.sections.length} Abschnitte</span>
          </div>
        </div>
      </header>

      {/* Section list */}
      <main className="max-w-2xl mx-auto px-4 py-6 space-y-3">
        {error && (
          <p className="text-red-600 text-sm p-3 bg-red-50 rounded-lg mb-2">{error}</p>
        )}

        {plan.sections.map((section, index) => (
          <button
            key={section.id}
            onClick={() => openSection(section)}
            disabled={loadingSection === section.id}
            className="w-full text-left bg-white border border-gray-200 rounded-xl p-4 hover:shadow-md hover:border-gray-300 transition-all disabled:opacity-60 group"
          >
            <div className="flex items-start justify-between gap-3">
              <div className="flex items-start gap-3 flex-1 min-w-0">
                <span className="flex-shrink-0 w-7 h-7 rounded-full bg-gray-100 text-gray-600 text-sm font-medium flex items-center justify-center">
                  {index + 1}
                </span>
                <div className="flex-1 min-w-0">
                  <p className="font-medium text-gray-900 group-hover:text-blue-600 transition-colors">
                    {section.title}
                  </p>
                  <p className="text-sm text-gray-500 mt-0.5">ca. {section.estimated_time} min</p>
                </div>
              </div>
              <div className="flex items-center gap-2 flex-shrink-0">
                <span
                  className={`text-xs font-medium px-2 py-0.5 rounded-full ${
                    TYPE_COLORS[section.type] ?? "bg-gray-100 text-gray-600"
                  }`}
                >
                  {TYPE_LABELS[section.type] ?? section.type}
                </span>
                {loadingSection === section.id ? (
                  <span className="text-gray-400 text-sm">…</span>
                ) : (
                  <span className="text-gray-300 group-hover:text-gray-400">→</span>
                )}
              </div>
            </div>
          </button>
        ))}
      </main>
    </div>
  );
}
