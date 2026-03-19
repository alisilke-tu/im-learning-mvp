"use client";

import { useEffect, useState } from "react";
import { useParams, useRouter } from "next/navigation";
import { generateLearningUnit, validateSession } from "@/lib/api";
import { storage } from "@/lib/storage";
import type { UnitResponse, PlanSection, DifficultyHint, QuizQuestion, SectionContent, ImageContent, Interaction } from "@/lib/types";

export default function CoursePage() {
  const { sectionId } = useParams<{ sectionId: string }>();
  const router = useRouter();
  const [unit, setUnit] = useState<UnitResponse | null>(null);
  const [section, setSection] = useState<PlanSection | null>(null);
  const [loading, setLoading] = useState(true);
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

      // Load stored unit (pre-fetched from plan page)
      const stored = sessionStorage.getItem(`unit_${sectionId}`);
      if (stored) {
        setUnit(JSON.parse(stored));
      }

      // Find section metadata from plan
      const plan = storage.getLearningPlan();
      if (!plan) {
        router.push("/plan");
        return;
      }
      const sec = plan.sections.find((s) => s.id === sectionId) ?? null;
      setSection(sec);
      setLoading(false);
    }
    init();
  }, [sectionId, router]);

  async function refetch(hint?: DifficultyHint) {
    const sessionId = storage.getSessionId();
    if (!sessionId || !section) return;

    setLoading(true);
    setError(null);
    try {
      const fresh = await generateLearningUnit(sessionId, section, hint);
      setUnit(fresh);
      sessionStorage.setItem(`unit_${sectionId}`, JSON.stringify(fresh));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Fehler beim Laden.");
    } finally {
      setLoading(false);
    }
  }

  // If no pre-fetched unit, fetch now
  useEffect(() => {
    if (!loading && section && !unit) {
      refetch();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [loading, section]);

  const plan = storage.getLearningPlan();
  const sections = plan?.sections ?? [];
  const currentIndex = sections.findIndex((s) => s.id === sectionId);
  const nextSection = sections[currentIndex + 1] ?? null;

  async function goToNextSection() {
    if (!nextSection) return;
    const sessionId = storage.getSessionId();
    if (!sessionId) return;
    try {
      const next = await generateLearningUnit(sessionId, nextSection);
      sessionStorage.setItem(`unit_${nextSection.id}`, JSON.stringify(next));
      router.push(`/course/${nextSection.id}`);
    } catch {
      router.push(`/course/${nextSection.id}`);
    }
  }

  return (
    <div className="min-h-screen bg-gray-50">
      {/* Header */}
      <header className="bg-white border-b border-gray-200 px-4 py-3 sticky top-0 z-10">
        <div className="max-w-2xl mx-auto flex items-center justify-between">
          <button
            onClick={() => router.push("/plan")}
            className="text-sm text-gray-500 hover:text-gray-700 flex items-center gap-1"
          >
            ← Lernplan
          </button>
          {section && (
            <div className="text-center flex-1 mx-4">
              <p className="text-sm font-medium text-gray-900 truncate">{section.title}</p>
              <p className="text-xs text-gray-500">
                {currentIndex + 1} / {sections.length}
              </p>
            </div>
          )}
          <div className="w-16" />
        </div>
      </header>

      <main className="max-w-2xl mx-auto px-4 py-6">
        {loading && (
          <div className="space-y-4">
            {[80, 100, 60, 90].map((w, i) => (
              <div
                key={i}
                className="h-4 bg-gray-200 rounded animate-pulse"
                style={{ width: `${w}%` }}
              />
            ))}
          </div>
        )}

        {error && (
          <p className="text-red-600 text-sm p-3 bg-red-50 rounded-lg mb-4">{error}</p>
        )}

        {!loading && unit && (
          <>
            <UnitContentView content={unit.content} />
          </>
        )}

        {/* Difficulty buttons — always visible once section is loaded */}
        {section && (
          <div className="mt-8 pt-6 border-t border-gray-200">
            <p className="text-sm font-medium text-gray-500 mb-3">War der Abschnitt passend?</p>
            <div className="flex gap-3">
              <button
                onClick={() => refetch("simplify")}
                disabled={loading}
                className="flex-1 py-2.5 px-4 border border-gray-300 rounded-xl text-sm text-gray-700 hover:bg-gray-50 transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
              >
                {loading ? "…" : "😅 Zu schwer — vereinfachen"}
              </button>
              <button
                onClick={() => refetch("deepen")}
                disabled={loading}
                className="flex-1 py-2.5 px-4 border border-gray-300 rounded-xl text-sm text-gray-700 hover:bg-gray-50 transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
              >
                {loading ? "…" : "🧠 Mehr Tiefe"}
              </button>
            </div>
          </div>
        )}

        {/* Navigation */}
        {section && (
          <div className="mt-6 flex gap-3">
            {nextSection ? (
              <button
                onClick={goToNextSection}
                disabled={loading}
                className="flex-1 py-3 px-6 bg-blue-600 text-white font-medium rounded-xl hover:bg-blue-700 transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
              >
                Weiter: {nextSection.title} →
              </button>
            ) : (
              <button
                onClick={() => router.push("/plan")}
                disabled={loading}
                className="flex-1 py-3 px-6 bg-green-600 text-white font-medium rounded-xl hover:bg-green-700 transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
              >
                🎉 Kurs abgeschlossen — zurück zur Übersicht
              </button>
            )}
          </div>
        )}
      </main>
    </div>
  );
}

// ── Content renderer ───────────────────────────────────────────────────────

function UnitContentView({ content }: { content: SectionContent }) {
  return (
    <div className="space-y-6">
      {/* Main text */}
      {content.text && (
        <div className="prose prose-gray max-w-none">
          <p className="text-gray-800 leading-relaxed whitespace-pre-line">{content.text}</p>
        </div>
      )}

      {/* Bullet points */}
      {content.bullets && content.bullets.length > 0 && (
        <ul className="space-y-2">
          {content.bullets.map((b, i) => (
            <li key={i} className="flex gap-2 text-gray-800">
              <span className="text-blue-500 mt-0.5 flex-shrink-0">•</span>
              <span>{b}</span>
            </li>
          ))}
        </ul>
      )}

      {/* Interactions (definitions / expandable) */}
      {content.interactions && content.interactions.length > 0 && (
        <div className="space-y-3">
          {content.interactions.map((item: Interaction, i: number) => (
            <DefinitionCard key={i} term={item.term} definition={item.explanation} />
          ))}
        </div>
      )}

      {/* Images */}
      {content.images && content.images.length > 0 && (
        <div className="space-y-4">
          {content.images.map((img: ImageContent, i: number) => (
            <ImageBlock key={i} imageId={img.image_id} caption={img.caption ?? undefined} explanation={img.explanation} />
          ))}
        </div>
      )}

      {/* Quiz */}
      {content.quiz_questions && content.quiz_questions.length > 0 && (
        <div className="space-y-4 mt-4">
          <h3 className="font-semibold text-gray-900">Wissenscheck</h3>
          {content.quiz_questions.map((q, i) => (
            <QuizCard key={i} question={q} index={i + 1} />
          ))}
        </div>
      )}
    </div>
  );
}

function DefinitionCard({ term, definition }: { term: string; definition: string }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="border border-gray-200 rounded-xl overflow-hidden">
      <button
        onClick={() => setOpen((v) => !v)}
        className="w-full text-left px-4 py-3 flex items-center justify-between hover:bg-gray-50 transition-colors"
      >
        <span className="font-medium text-gray-900">{term}</span>
        <span className="text-gray-400 text-sm">{open ? "▲" : "▼"}</span>
      </button>
      {open && (
        <div className="px-4 pb-3 pt-1 text-gray-700 text-sm border-t border-gray-100 bg-gray-50">
          {definition}
        </div>
      )}
    </div>
  );
}

function ImageBlock({ imageId, caption, explanation }: { imageId: string; caption?: string; explanation: string }) {
  const base = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
  // image_id is the UUID filename; backend serves /images/{uuid}.png
  const filename = imageId.endsWith(".png") || imageId.endsWith(".jpg") ? imageId : `${imageId}.png`;
  const url = `${base}/images/${filename}`;
  return (
    <figure className="rounded-xl overflow-hidden border border-gray-200">
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img src={url} alt={caption ?? explanation} className="w-full object-contain bg-white" />
      {(caption || explanation) && (
        <figcaption className="px-4 py-2 text-sm text-gray-500 bg-gray-50 leading-relaxed">
          {caption ?? explanation}
        </figcaption>
      )}
    </figure>
  );
}

function QuizCard({ question, index }: { question: QuizQuestion; index: number }) {
  const [selected, setSelected] = useState<number | null>(null);
  const revealed = selected !== null;

  return (
    <div className="bg-white border border-gray-200 rounded-xl p-4">
      <p className="font-medium text-gray-900 mb-3">
        {index}. {question.question}
      </p>
      <div className="space-y-2">
        {question.options.map((opt, i) => {
          const isCorrect = i === question.correct_index;
          const isSelected = selected === i;

          let styles = "border-gray-200 bg-white text-gray-700 hover:border-gray-300 hover:bg-gray-50";
          if (revealed) {
            if (isCorrect) styles = "border-green-400 bg-green-50 text-green-800";
            else if (isSelected) styles = "border-red-300 bg-red-50 text-red-800";
            else styles = "border-gray-100 bg-gray-50 text-gray-400";
          }

          return (
            <button
              key={i}
              onClick={() => !revealed && setSelected(i)}
              disabled={revealed}
              className={`w-full text-left px-3 py-2.5 border rounded-lg text-sm transition-colors ${styles}`}
            >
              {opt}
            </button>
          );
        })}
      </div>
      {revealed && question.explanation && (
        <p className="mt-3 text-sm text-gray-600 bg-gray-50 rounded-lg p-3">
          💡 {question.explanation}
        </p>
      )}
    </div>
  );
}
