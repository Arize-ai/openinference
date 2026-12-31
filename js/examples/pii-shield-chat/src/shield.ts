import { choice, noul, TypeSafeClient } from "@typesafe-ai/sdk";

/** Jev's verdict for one piece of text. */
export interface ShieldVerdict {
  /** Probability, from zero to one, that the text reveals personal information. */
  personal: number;
  /** The kind of personal information Jev picked, or `none`. */
  kind: string;
  /** Whether the text should be hidden from the reader. */
  hide: boolean;
  /** Round-trip time of the Jev call, in milliseconds. */
  latencyMs: number;
}

/** The probability at or above which a sentence is hidden. */
const HIDE_THRESHOLD = 0.5;

/**
 * The browser calls TypeSafe through the dev server's `/typesafe` proxy, which
 * adds the real API key. The key here is a placeholder, so nothing secret is
 * exposed by `dangerouslyAllowBrowser`.
 */
const typesafe = new TypeSafeClient({
  apiKey: "added-by-dev-server-proxy",
  baseURL: new URL("/typesafe", window.location.origin).href,
  dangerouslyAllowBrowser: true,
});

/**
 * Asks Jev whether a sentence reveals personal information.
 *
 * @param params.sentence - The sentence to check.
 * @param params.previous - The sentence before it, for context, if any.
 * @returns Jev's verdict.
 */
export async function checkSentence({
  sentence,
  previous,
}: {
  sentence: string;
  previous?: string;
}): Promise<ShieldVerdict> {
  const started = performance.now();
  const { answers } = await typesafe.systemOne({
    state: { sentence, previousSentence: previous ?? null },
    questions: {
      personal: noul(
        "Does `sentence` reveal personal information about a specific person: their name, email address, phone number, home address, date of birth, or payment card?",
      ),
      kind: choice("Which kind of personal information does `sentence` reveal?", {
        name: "A person's name",
        contact: "An email address or phone number",
        address: "A home or mailing address",
        birthdate: "A date of birth",
        payment: "Payment card details",
        none: "No personal information",
      }),
    },
  });
  return {
    personal: answers.personal.noul,
    kind: answers.kind.choice,
    hide: answers.personal.noul >= HIDE_THRESHOLD,
    latencyMs: Math.round(performance.now() - started),
  };
}
