import type { ExternalGenerationEvidence } from "../types";
import { externalUrl } from "../lib/externalSources";

function cleanAnswerText(value: string) {
  return value
    .replace(/\[[a-f0-9]{8,12}-\d+\]/gi, "")
    .replace(/\*\*/g, "")
    .replace(/^\s*\*\s+/gm, "- ")
    .replace(/[ \t]+\n/g, "\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

export function AnswerContent({ answer, externalEvidence = [] }: { answer: string; externalEvidence?: ExternalGenerationEvidence[] }) {
  const cleaned = cleanAnswerText(answer);
  const citations = new Map(externalEvidence.map(item => [item.citation, item]));
  function inline(text: string) {
    return text.split(/(\[W\d+\])/g).map((part, index) => {
      const evidence = /^\[W\d+\]$/.test(part) ? citations.get(part.slice(1, -1)) : undefined;
      const url = evidence && externalUrl(evidence.url);
      return url ? <a className="external-citation" key={index} href={url} target="_blank" rel="noopener noreferrer"
        aria-label={`External source ${evidence.citation}: ${evidence.source}`}>{part}</a> : part;
    });
  }

  if (!cleaned) {
    return <p>The answer will appear here after the ADK coordinator retrieves evidence from your sources.</p>;
  }

  const blocks = cleaned.split(/\n\s*\n/).filter(Boolean);
  return (
    <div className="answer-content">
      {blocks.map((block, blockIndex) => {
        const lines = block.split("\n").map((line) => line.trim()).filter(Boolean);
        const isList = lines.length > 1 && lines.every((line) => line.startsWith("- "));
        const hasHeadingAndList =
          lines.length > 2 &&
          lines[0].endsWith(":") &&
          lines.slice(1).every((line) => line.startsWith("- "));
        if (isList) {
          return (
            <ul key={blockIndex}>
              {lines.map((line, lineIndex) => <li key={lineIndex}>{inline(line.replace(/^- /, ""))}</li>)}
            </ul>
          );
        }
        if (hasHeadingAndList) {
          return (
            <div className="answer-section" key={blockIndex}>
              <h3>{inline(lines[0].replace(/:$/, ""))}</h3>
              <ul>
                {lines.slice(1).map((line, lineIndex) => <li key={lineIndex}>{inline(line.replace(/^- /, ""))}</li>)}
              </ul>
            </div>
          );
        }
        return lines.map((line, lineIndex) => {
          if (line.endsWith(":") && line.length < 48) {
            return <h3 key={`${blockIndex}-${lineIndex}`}>{inline(line.replace(/:$/, ""))}</h3>;
          }
          if (line.startsWith("- ")) {
            return <ul key={`${blockIndex}-${lineIndex}`}><li>{inline(line.replace(/^- /, ""))}</li></ul>;
          }
          return <p key={`${blockIndex}-${lineIndex}`}>{inline(line)}</p>;
        });
      })}
    </div>
  );
}
