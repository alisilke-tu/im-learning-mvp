"use client";

import { useEffect } from "react";
import { useRouter } from "next/navigation";
import { storage } from "@/lib/storage";
import { validateSession } from "@/lib/api";

export default function RootPage() {
  const router = useRouter();

  useEffect(() => {
    async function check() {
      const sessionId = storage.getSessionId();

      if (!sessionId) {
        router.replace("/onboarding");
        return;
      }

      const valid = await validateSession(sessionId);
      if (!valid) {
        storage.clearAll();
        router.replace("/onboarding");
        return;
      }

      const plan = storage.getLearningPlan();
      if (plan) {
        router.replace("/plan");
      } else {
        router.replace("/topic");
      }
    }

    check();
  }, [router]);

  return (
    <div className="min-h-screen bg-gray-50 flex items-center justify-center">
      <div className="flex gap-1.5">
        <span className="w-2 h-2 bg-blue-500 rounded-full animate-bounce [animation-delay:0ms]" />
        <span className="w-2 h-2 bg-blue-500 rounded-full animate-bounce [animation-delay:150ms]" />
        <span className="w-2 h-2 bg-blue-500 rounded-full animate-bounce [animation-delay:300ms]" />
      </div>
    </div>
  );
}


