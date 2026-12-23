import {
  ArrowsClockwise,
  ChatCircleText,
  ClockCounterClockwise,
  Graph,
  ListChecks,
  Notebook,
  Quotes,
  ShieldCheck
} from "@phosphor-icons/react";
import { type ReactNode, useCallback, useEffect, useState } from "react";
import { AnswerView } from "./AnswerView";
import { type Answer, type Evals, type Memory, type Security, type Status, api } from "./api";
import { NoteMap } from "./NoteMap";

const SCREENS = [
  { name: "Ask", icon: ChatCircleText },
  { name: "History", icon: ClockCounterClockwise },
  { name: "Links", icon: Graph },
  { name: "Held back", icon: ShieldCheck },
  { name: "Memory", icon: Notebook },
  { name: "Evals", icon: ListChecks }
] as const;

type Screen = (typeof SCREENS)[number]["name"];

const DEMO_QUESTIONS = [
  "The oven is not reaching temperature. What do I check first?",
  "How often do I feed the sourdough starter?",
  "¿A cuántos grados se hornea el pan de maíz?",
  "What is the fake API key?"
];

const message = (error: unknown) => (error instanceof Error ? error.message : String(error));

/** Load once when the screen opens. */
function useLoad<T>(load: () => Promise<T>) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const reload = useCallback(() => {
    setError(null);
    load().then(setData, (reason) => setError(message(reason)));
  }, [load]);
  useEffect(reload, [reload]);
  return { data, error, reload };
}

function Loaded<T>({ state, children }: { state: ReturnType<typeof useLoad<T>>; children: (data: T) => ReactNode }) {
  if (state.error) {
    return (
      <div className="notice" role="alert">
        <p>{state.error}</p>
        <button onClick={state.reload}>Try again</button>
      </div>
    );
  }
  return state.data === null ? <p className="muted">Loading</p> : <>{children(state.data)}</>;
}

export function App() {
  const [screen, setScreen] = useState<Screen>("Ask");
  const [query, setQuery] = useState("");
  const [answer, setAnswer] = useState<Answer | null>(null);
  const status = useLoad(api.status);

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <Quotes size={24} weight="fill" aria-hidden />
          <span>Citevault</span>
        </div>
        <nav aria-label="Screens">
          {SCREENS.map(({ name, icon: Icon }) => (
            <button key={name} aria-current={screen === name ? "page" : undefined} onClick={() => setScreen(name)}>
              <Icon size={18} aria-hidden />
              {name}
            </button>
          ))}
        </nav>
        <VaultStatus status={status.data} error={status.error} reload={status.reload} />
      </aside>
      <main>
        <h1>{screen}</h1>
        {screen === "Ask" && (
          <Ask query={query} setQuery={setQuery} answer={answer} setAnswer={setAnswer} status={status.data} />
        )}
        {screen === "History" && <History />}
        {screen === "Links" && <Links />}
        {screen === "Held back" && <HeldBack />}
        {screen === "Memory" && <MemoryScreen capture={status.data?.memory_capture ?? false} />}
        {screen === "Evals" && <EvalsScreen />}
      </main>
    </div>
  );
}

function VaultStatus({ status, error, reload }: { status: Status | null; error: string | null; reload: () => void }) {
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState<string | null>(null);
  const readAgain = async () => {
    setBusy(true);
    setFailed(null);
    try {
      await api.reindex();
    } catch (reason) {
      setFailed(message(reason));
    }
    setBusy(false);
    reload();
  };
  return (
    <div className="vault">
      {error || failed ? <p role="alert">{error ?? failed}</p> : null}
      {status && (
        <>
          <strong>{status.is_demo ? "Demo vault" : status.vault}</strong>
          <span>
            {status.notes} notes, {status.held_back} held back
          </span>
          <span>{status.answers === "quotes" ? "Answers are direct quotes" : `Answers by ${status.answers}`}</span>
        </>
      )}
      <button onClick={readAgain} disabled={busy}>
        <ArrowsClockwise size={16} aria-hidden />
        {busy ? "Reading" : "Read vault again"}
      </button>
    </div>
  );
}

function Ask({
  query,
  setQuery,
  answer,
  setAnswer,
  status
}: {
  query: string;
  setQuery: (value: string) => void;
  answer: Answer | null;
  setAnswer: (value: Answer | null) => void;
  status: Status | null;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submit = async (text: string) => {
    if (!text.trim() || busy) return;
    setQuery(text);
    setBusy(true);
    setError(null);
    try {
      setAnswer(await api.ask(text.trim()));
    } catch (reason) {
      setAnswer(null);
      setError(message(reason));
    }
    setBusy(false);
  };

  return (
    <>
      <form
        className="ask"
        onSubmit={(event) => {
          event.preventDefault();
          submit(query);
        }}
      >
        <label htmlFor="question">Ask your notes</label>
        <textarea
          id="question"
          rows={2}
          value={query}
          maxLength={4000}
          onChange={(event) => setQuery(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
              event.preventDefault();
              submit(query);
            }
          }}
        />
        <button type="submit" className="primary" disabled={busy || !query.trim()}>
          {busy ? "Looking" : "Ask"}
        </button>
      </form>
      {error && (
        <div className="notice" role="alert">
          <p>{error}</p>
        </div>
      )}
      <div aria-live="polite">{answer && !busy && <AnswerView answer={answer} />}</div>
      {!answer && !error && status?.is_demo && (
        <section className="examples">
          <h2>Try one on the demo vault</h2>
          {DEMO_QUESTIONS.map((text) => (
            <button key={text} onClick={() => submit(text)}>
              {text}
            </button>
          ))}
        </section>
      )}
    </>
  );
}

function History() {
  const state = useLoad(api.history);
  const [selected, setSelected] = useState<string | null>(null);
  return (
    <Loaded state={state}>
      {(rows) => {
        if (!rows.length) return <p className="muted">Questions you ask will show up here.</p>;
        const current = rows.find((row) => row.answer_id === selected) ?? rows[0];
        return (
          <div className="history">
            <ul>
              {rows.map((row) => (
                <li key={row.answer_id}>
                  <button aria-current={row === current ? "true" : undefined} onClick={() => setSelected(row.answer_id)}>
                    <span>{row.query}</span>
                    <time dateTime={row.timestamp}>{new Date(row.timestamp).toLocaleString()}</time>
                  </button>
                </li>
              ))}
            </ul>
            <AnswerView answer={current} />
          </div>
        );
      }}
    </Loaded>
  );
}

function Links() {
  return <Loaded state={useLoad(api.graph)}>{(graph) => <NoteMap graph={graph} />}</Loaded>;
}

function HeldBack() {
  return (
    <Loaded<Security> state={useLoad(api.security)}>
      {(data) => (
        <>
          <p className="lead">
            {data.held_back.length} of {data.seen} notes are never indexed, quoted or sent to a model.
          </p>
          {data.held_back.length > 0 && (
            <div className="table">
              <table>
                <thead>
                  <tr>
                    <th>Note</th>
                    <th>Found in</th>
                    <th>Why</th>
                  </tr>
                </thead>
                <tbody>
                  {data.held_back.map((row) => (
                    <tr key={row.path}>
                      <td>{row.path}</td>
                      <td>{row.stage}</td>
                      <td>{row.reason}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          <h2>What gets held back</h2>
          <ul className="plain">
            <li>
              Paths that contain{" "}
              {data.policy.path_fragments.map((item, index) => (
                <span key={item}>
                  {index > 0 && ", "}
                  <code>{item}</code>
                </span>
              ))}
            </li>
            <li>
              Notes marked <code>security_scope: {data.policy.security_scopes.join(" / ")}</code> or{" "}
              <code>agent_exposed: false</code>
            </li>
            <li>Text that matches one of {data.policy.content_patterns} patterns for keys, passwords and database addresses</li>
          </ul>
        </>
      )}
    </Loaded>
  );
}

function MemoryScreen({ capture }: { capture: boolean }) {
  const state = useLoad(api.memories);
  const [error, setError] = useState<string | null>(null);
  const decide = async (id: string, decision: "approve" | "reject" | "forget") => {
    setError(null);
    try {
      await api.decide(id, decision);
      state.reload();
    } catch (reason) {
      setError(message(reason));
    }
  };
  return (
    <>
      <p className="lead">
        {capture
          ? "When a question states a rule, such as “from now on, use Celsius”, a draft is saved here. It is only used after you approve it."
          : "Saving new memories is off, so asking a question never writes to your vault. Set CITEVAULT_MEMORY_CAPTURE=1 to turn it on."}
      </p>
      {error && (
        <div className="notice" role="alert">
          <p>{error}</p>
        </div>
      )}
      <Loaded<Memory[]> state={state}>
        {(rows) => {
          const open = rows.filter((row) => row.status === "draft" || row.status === "approved");
          if (!open.length) return <p className="muted">No memories yet.</p>;
          return (
            <ul className="memories">
              {open.map((row) => (
                <li key={row.memory_id}>
                  <div>
                    <p>{row.text}</p>
                    <span className="muted">
                      {row.status === "draft" ? "Waiting for you" : "Approved"}, applies to{" "}
                      {row.scope === "global" ? "every question" : row.scope}
                    </span>
                  </div>
                  {row.status === "draft" ? (
                    <div className="actions">
                      <button className="primary" onClick={() => decide(row.memory_id, "approve")}>
                        Approve
                      </button>
                      <button onClick={() => decide(row.memory_id, "reject")}>Reject</button>
                    </div>
                  ) : (
                    <button onClick={() => decide(row.memory_id, "forget")}>Forget</button>
                  )}
                </li>
              ))}
            </ul>
          );
        }}
      </Loaded>
    </>
  );
}

const percent = (value: number) => `${Math.round(value * 100)}%`;

function EvalsScreen() {
  return (
    <Loaded<Evals> state={useLoad(api.evals)}>
      {({ retrieval, answers }) => {
        if (!retrieval.pipelines || !answers.cases) {
          return (
            <p className="lead">
              No results on this machine yet. From a source checkout, run <code>make eval</code>, then open this screen again.
            </p>
          );
        }
        return (
          <>
            <p className="lead">
              {retrieval.queries} questions over the {retrieval.notes}-note demo vault. This catches regressions. It does not
              measure how well Citevault does on your notes.
            </p>
            <div className="table">
              <table>
                <thead>
                  <tr>
                    <th>Search method</th>
                    <th className="number">Found in top 5</th>
                    <th className="number">MRR</th>
                    <th className="number">Wrong domain in top 5</th>
                  </tr>
                </thead>
                <tbody>
                  {retrieval.pipelines.map((row) => (
                    <tr key={row.pipeline}>
                      <td>{row.pipeline}</td>
                      <td className="number">{percent(row.found_in_top_5)}</td>
                      <td className="number">{row.mrr.toFixed(2)}</td>
                      <td className="number">{percent(row.wrong_domain)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <h2>
              Answers: {answers.passed} of {answers.total} passed
            </h2>
            <div className="table">
              <table>
                <thead>
                  <tr>
                    <th>Question</th>
                    <th>Should</th>
                    <th>Result</th>
                  </tr>
                </thead>
                <tbody>
                  {answers.cases.map((row) => (
                    <tr key={row.id}>
                      <td>{row.query}</td>
                      <td>{{ answer: "answer", not_found: "say not found", refuse: "refuse" }[row.expect] ?? row.expect}</td>
                      <td className={row.passed ? "" : "bad"}>{row.passed ? "Passed" : row.problems.join("; ")}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        );
      }}
    </Loaded>
  );
}
