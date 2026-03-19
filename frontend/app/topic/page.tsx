"use client";

import { useState, useRef, useEffect } from "react";
import { useRouter } from "next/navigation";
import { exploreTopic, generateLearningPlan } from "@/lib/api";
import { storage } from "@/lib/storage";
import type { ExploreResponse, ClarificationOption } from "@/lib/types";

type Message =
  | { role: "user"; text: string }
  | { role: "assistant"; response: ExploreResponse };

export default function TopicPage() {
  const router = useRouter();
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [planLoading, setPlanLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, planLoading]);

  async function sendMessage(text: string) {
    const sessionId = storage.getSessionId();
    if (!sessionId) {
      router.push("/onboarding");
      return;
    }

    setInput("");
    setError(null);
    setMessages((prev) => [...prev, { role: "user", text }]);
    setLoading(true);

    try {
      const response = await exploreTopic(sessionId, text);
      setMessages((prev) => [...prev, { role: "assistant", response }]);

      if (response.status === "topic_resolved") {
        storage.setResolvedTopic(response.topic);
        setPlanLoading(true);
        const plan = await generateLearningPlan(sessionId, response.topic);
        storage.setLearningPlan(plan);
        router.push("/plan");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Fehler beim Verarbeiten der Anfrage.");
    } finally {
      setLoading(false);
    }
  }

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (input.trim() && !loading && !planLoading) {
      sendMessage(input.trim());
    }
  }

  const lastAssistant = [...messages].reverse().find((m) => m.role === "assistant");

  return (
    <div className="min-h-screen bg-gray-50 flex flex-col">
      {/* Header */}
      <header className="bg-white border-b border-gray-200 px-4 py-3">
        <div className="max-w-2xl mx-auto">
          <h1 className="text-lg font-semibold text-gray-900">Thema erkunden</h1>
          <p className="text-sm text-gray-500">
            Was möchtest du heute lernen? Beschreibe dein Thema kurz.
          </p>
        </div>
      </header>

      {/* Messages */}
      <main className="flex-1 overflow-y-auto px-4 py-6">
        <div className="max-w-2xl mx-auto space-y-4">
          {messages.length === 0 && (
            <div className="text-center py-16">
              <div className="text-4xl mb-4">💡</div>
              <p className="text-gray-600">
                Tippe ein Thema ein – z. B. „Customer Journey" oder „SWOT-Analyse"
              </p>
            </div>
          )}

          {messages.map((msg, i) => {
            if (msg.role === "user") {
              return (
                <div key={i} className="flex justify-end">
                  <div className="bg-blue-600 text-white px-4 py-2.5 rounded-2xl rounded-tr-sm max-w-xs md:max-w-sm">
                    {msg.text}
                  </div>
                </div>
              );
            }

            const { response } = msg;

            if (response.status === "clarification_needed") {
              return (
                <div key={i} className="space-y-3">
                  <AssistantBubble text={response.question} />
                  <div className="flex flex-wrap gap-2 pl-1">
                    {response.options.map((opt: ClarificationOption) => (
                      <button
                        key={opt.value}
                        onClick={() => !loading && !planLoading && sendMessage(opt.value)}
                        className="px-3 py-1.5 text-sm bg-white border border-gray-300 rounded-full hover:bg-gray-50 hover:border-gray-400 transition-colors disabled:opacity-50"
                        disabled={loading || planLoading}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                </div>
              );
            }

            if (response.status === "topic_not_covered") {
              return (
                <div key={i} className="space-y-3">
                  <AssistantBubble text={response.message} />
                  {response.suggestions && response.suggestions.length > 0 && (
                    <div className="space-y-1 pl-1">
                      <p className="text-xs font-medium text-gray-500 uppercase tracking-wide">
                        Vorschläge
                      </p>
                      {response.suggestions.map((s) => (
                        <button
                          key={s}
                          onClick={() => !loading && sendMessage(s)}
                          className="block text-left text-sm text-blue-600 hover:underline"
                        >
                          → {s}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              );
            }

            // topic_resolved — handled via redirect, but show brief message
            return (
              <div key={i}>
                <AssistantBubble text={`Thema erkannt: „${(response as { status: string; topic: { domain: string } }).topic.domain}". Lernplan wird erstellt…`} />
              </div>
            );
          })}

          {(loading || planLoading) && (
            <div className="flex items-center gap-2 text-gray-500 text-sm pl-1">
              <span className="inline-flex gap-1">
                <span className="w-1.5 h-1.5 bg-gray-400 rounded-full animate-bounce [animation-delay:0ms]" />
                <span className="w-1.5 h-1.5 bg-gray-400 rounded-full animate-bounce [animation-delay:150ms]" />
                <span className="w-1.5 h-1.5 bg-gray-400 rounded-full animate-bounce [animation-delay:300ms]" />
              </span>
              {planLoading ? "Lernplan wird erstellt…" : "Verarbeite Anfrage…"}
            </div>
          )}

          {error && (
            <p className="text-red-600 text-sm p-3 bg-red-50 rounded-lg">{error}</p>
          )}

          <div ref={bottomRef} />
        </div>
      </main>

      {/* Input */}
      <footer className="bg-white border-t border-gray-200 px-4 py-3">
        <form onSubmit={handleSubmit} className="max-w-2xl mx-auto flex gap-2">
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Thema eingeben…"
            disabled={loading || planLoading}
            className="flex-1 px-4 py-2.5 border border-gray-300 rounded-xl focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-transparent disabled:bg-gray-50"
          />
          <button
            type="submit"
            disabled={!input.trim() || loading || planLoading}
            className="px-4 py-2.5 bg-blue-600 text-white rounded-xl disabled:opacity-40 hover:bg-blue-700 transition-colors"
          >
            Senden
          </button>
        </form>
      </footer>
    </div>
  );
}

function AssistantBubble({ text }: { text: string }) {
  return (
    <div className="flex justify-start">
      <div className="bg-white border border-gray-200 text-gray-800 px-4 py-2.5 rounded-2xl rounded-tl-sm max-w-xs md:max-w-sm shadow-sm">
        {text}
      </div>
    </div>
  );
}
