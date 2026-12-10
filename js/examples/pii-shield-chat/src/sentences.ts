/**
 * Splits streamed text into sentences as it arrives.
 *
 * A sentence ends at `.`, `!` or `?` followed by whitespace, or at a line
 * break. A `.` inside a word, as in an email address, does not end a sentence.
 */
export class SentenceSplitter {
  /** Text received since the last complete sentence. */
  private buffer = "";

  /**
   * Adds streamed text.
   *
   * @param delta - The next piece of the stream.
   * @returns The sentences that this text completed, in order.
   */
  push(delta: string): string[] {
    this.buffer += delta;
    const sentences: string[] = [];
    const boundary = /[.!?](?=\s)\s*|\n+/g;
    let start = 0;
    let match: RegExpExecArray | null;
    while ((match = boundary.exec(this.buffer)) !== null) {
      const end = match.index + match[0].length;
      // A boundary at the very end may still grow, for example "\n" before "\n\n".
      if (end === this.buffer.length) {
        break;
      }
      sentences.push(this.buffer.slice(start, end));
      start = end;
    }
    this.buffer = this.buffer.slice(start);
    return sentences;
  }

  /** The text of the sentence that is still arriving. */
  get pending(): string {
    return this.buffer;
  }

  /**
   * Ends the stream.
   *
   * @returns The last sentence, if any text is left.
   */
  flush(): string | undefined {
    const rest = this.buffer;
    this.buffer = "";
    return rest.length > 0 ? rest : undefined;
  }
}
