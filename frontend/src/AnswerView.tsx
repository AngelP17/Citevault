import type { Answer } from "./api";

const VERDICT: Record<Answer["confidence_behavior"], string> = {
  answer: "Your notes cover this",
  answer_with_caveat: "Your notes cover part of this",
  clarify: "Your notes barely cover this",
  insufficient_context: "Not in your notes",
  refuse_secret: "Refused"
};

export function AnswerView({ answer }: { answer: Answer }) {
  const { retrieval } = answer;
  // In quote mode the answer is the passages, which are shown below with their sources.
  const showText = answer.answered_by === "model" || answer.citations.length === 0;
  return (
    <article className="answer">
      <h2>{answer.query}</h2>
      <p className="verdict">{VERDICT[answer.confidence_behavior]}</p>
      {showText && <p className="text">{answer.answer}</p>}
      {answer.citations.map((item) => (
        <figure key={item.number}>
          <blockquote>{item.quote}</blockquote>
          <figcaption>
            <span>{item.number}</span>
            {item.source}
          </figcaption>
        </figure>
      ))}
      <details>
        <summary>How this was found</summary>
        <dl>
          <dt>Searched</dt>
          <dd>
            {answer.route.domain === "unknown" ? "every note" : `only the ${answer.route.domain} domain`} ({answer.route.reason})
          </dd>
          <dt>Match score</dt>
          <dd>
            {answer.confidence.toFixed(2)}: {answer.confidence_reason.join(", ")}
          </dd>
          <dt>By vector</dt>
          <dd>{retrieval.dense.slice(0, 5).join(", ") || "nothing"}</dd>
          <dt>By keyword</dt>
          <dd>{retrieval.keyword.slice(0, 5).join(", ") || "nothing"}</dd>
          <dt>By link</dt>
          <dd>{retrieval.links.join(", ") || "nothing"}</dd>
          <dt>Final order</dt>
          <dd>{retrieval.final.map((row) => `${row.source} (${row.score.toFixed(2)})`).join(", ") || "nothing"}</dd>
        </dl>
      </details>
    </article>
  );
}
