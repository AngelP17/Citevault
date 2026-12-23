import { Background, Controls, type Edge, type Node, ReactFlow } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { useMemo, useState } from "react";
import type { NoteGraph } from "./api";

const SHOWN = 150;

/** One column per domain, most-linked notes first. */
function layout(graph: NoteGraph): { nodes: Node[]; edges: Edge[]; hidden: number } {
  const links = new Map<string, number>();
  for (const { source, target } of graph.edges) {
    links.set(source, (links.get(source) ?? 0) + 1);
    links.set(target, (links.get(target) ?? 0) + 1);
  }
  const ordered = [...graph.nodes].sort((a, b) => (links.get(b.id) ?? 0) - (links.get(a.id) ?? 0)).slice(0, SHOWN);
  const domains = [...new Set(ordered.map((node) => node.domain))].sort();
  const rows = new Map<string, number>();
  const nodes = ordered.map((node) => {
    const row = rows.get(node.domain) ?? 0;
    rows.set(node.domain, row + 1);
    return {
      id: node.id,
      position: { x: domains.indexOf(node.domain) * 280, y: row * 90 },
      data: { label: node.title }
    };
  });
  const shown = new Set(nodes.map((node) => node.id));
  const edges = graph.edges
    .filter((edge) => shown.has(edge.source) && shown.has(edge.target))
    .map((edge) => ({ id: `${edge.source}\n${edge.target}`, ...edge }));
  return { nodes, edges, hidden: graph.nodes.length - nodes.length };
}

export function NoteMap({ graph }: { graph: NoteGraph }) {
  const [domain, setDomain] = useState("all");
  const domains = useMemo(() => [...new Set(graph.nodes.map((node) => node.domain))].sort(), [graph]);
  const { nodes, edges, hidden } = useMemo(
    () => layout({ ...graph, nodes: graph.nodes.filter((node) => domain === "all" || node.domain === domain) }),
    [graph, domain]
  );
  if (!graph.nodes.length) return <p className="muted">There are no notes to show.</p>;
  return (
    <>
      <div className="map-bar">
        <p className="muted">
          {nodes.length} notes, {edges.length} links
          {hidden > 0 && `. The ${hidden} least linked are not drawn`}
        </p>
        {domains.length > 1 && (
          <label>
            Domain
            <select value={domain} onChange={(event) => setDomain(event.target.value)}>
              <option value="all">All</option>
              {domains.map((name) => (
                <option key={name} value={name}>
                  {name === "unknown" ? "none" : name}
                </option>
              ))}
            </select>
          </label>
        )}
      </div>
      <div className="map">
        <ReactFlow key={domain} nodes={nodes} edges={edges} fitView minZoom={0.1} nodesConnectable={false} colorMode="dark">
          <Background color="#262626" gap={24} />
          <Controls showInteractive={false} />
        </ReactFlow>
      </div>
    </>
  );
}
