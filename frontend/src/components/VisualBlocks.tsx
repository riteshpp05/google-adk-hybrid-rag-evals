import { BarChart3, Check, Code2, Copy, Network } from "lucide-react";
import { useEffect, useId, useMemo, useState } from "react";

let mermaidInitialized = false;

function ensureMermaidReady(mermaidApi: typeof import("mermaid").default) {
  if (mermaidInitialized) return;
  mermaidApi.initialize({
    startOnLoad: false,
    securityLevel: "strict",
    theme: "neutral",
    fontFamily: "Inter, -apple-system, BlinkMacSystemFont, sans-serif",
  });
  mermaidInitialized = true;
}

interface BlockHeaderProps {
  kind: "diagram" | "chart";
  title: string;
  showRaw: boolean;
  onToggleRaw: () => void;
  rawText: string;
}

function VisualCardHeader({ kind, title, showRaw, onToggleRaw, rawText }: BlockHeaderProps) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    await navigator.clipboard.writeText(rawText);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1500);
  };

  return (
    <div className="flex items-center justify-between border-b border-zinc-200/80 bg-[#FAFAFA] px-3 py-1.5 text-[11px]">
      <span className="flex items-center gap-1.5 font-medium text-zinc-700">
        {kind === "diagram" ? (
          <Network className="h-3.5 w-3.5 text-zinc-500" strokeWidth={1.6} />
        ) : (
          <BarChart3 className="h-3.5 w-3.5 text-zinc-500" strokeWidth={1.6} />
        )}
        <span className="truncate">{title}</span>
      </span>
      <div className="flex items-center gap-1">
        <button
          type="button"
          onClick={onToggleRaw}
          className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-zinc-500 transition hover:bg-zinc-200/60 hover:text-zinc-900"
        >
          <Code2 className="h-3 w-3" strokeWidth={1.6} />
          <span>{showRaw ? "Visual" : "Code"}</span>
        </button>
        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-zinc-500 transition hover:bg-zinc-200/60 hover:text-zinc-900"
          title="Copy source"
        >
          {copied ? (
            <Check className="h-3 w-3 text-emerald-600" strokeWidth={1.75} />
          ) : (
            <Copy className="h-3 w-3" strokeWidth={1.6} />
          )}
        </button>
      </div>
    </div>
  );
}

interface MermaidBlockProps {
  code: string;
  isStreaming?: boolean;
}

export function MermaidBlock({ code, isStreaming = false }: MermaidBlockProps) {
  const reactId = useId().replace(/[^a-zA-Z0-9_-]/g, "");
  const [svgMarkup, setSvgMarkup] = useState<string | null>(null);
  const [renderFailed, setRenderFailed] = useState(false);
  const [showRaw, setShowRaw] = useState(false);

  const trimmed = code.trim();

  useEffect(() => {
    if (isStreaming || !trimmed) {
      setSvgMarkup(null);
      setRenderFailed(false);
      return;
    }

    let cancelled = false;
    (async () => {
      try {
        const { default: mermaidApi } = await import("mermaid");
        ensureMermaidReady(mermaidApi);
        await mermaidApi.parse(trimmed);
        const { svg } = await mermaidApi.render(`cairn-mmd-${reactId}`, trimmed);
        if (!cancelled) {
          setSvgMarkup(svg);
          setRenderFailed(false);
        }
      } catch {
        if (!cancelled) {
          setSvgMarkup(null);
          setRenderFailed(true);
        }
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [isStreaming, reactId, trimmed]);

  if ((renderFailed && !isStreaming) || !trimmed) {
    return (
      <pre>
        <code className="language-mermaid">{code}</code>
      </pre>
    );
  }

  return (
    <div
      data-testid="mermaid-graph-card"
      className="my-3 overflow-hidden rounded-xl border border-zinc-200/90 bg-white shadow-2xs"
    >
      <VisualCardHeader
        kind="diagram"
        title={isStreaming ? "Diagram (streaming...)" : "Diagram"}
        showRaw={showRaw}
        onToggleRaw={() => setShowRaw((prev) => !prev)}
        rawText={trimmed}
      />
      {showRaw || isStreaming || !svgMarkup ? (
        <pre className="!my-0 !rounded-none !border-0">
          <code className="language-mermaid">{trimmed}</code>
        </pre>
      ) : (
        <div
          data-testid="mermaid-svg-output"
          className="max-h-[560px] overflow-auto bg-white p-4 [&_svg]:mx-auto [&_svg]:h-auto [&_svg]:max-w-full"
          dangerouslySetInnerHTML={{ __html: svgMarkup }}
        />
      )}
    </div>
  );
}

interface ChartDatum {
  label: string;
  value: number;
}

interface ChartSpec {
  type: "bar" | "line";
  title: string;
  unit: string;
  data: ChartDatum[];
}

function parseNumericValue(raw: unknown): number {
  if (typeof raw === "number") return Number.isFinite(raw) ? raw : NaN;
  if (typeof raw !== "string") return NaN;
  const cleaned = raw
    .trim()
    .replace(/^[₹$€£]\s*/, "")
    .replace(/\s*%$/, "")
    .replace(/,/g, "");
  if (!cleaned) return NaN;
  const num = Number(cleaned);
  return Number.isFinite(num) ? num : NaN;
}

export function parseChartSpec(rawJson: string): ChartSpec | null {
  const candidates = [rawJson.trim()];
  const firstBrace = candidates[0].indexOf("{");
  const lastBrace = candidates[0].lastIndexOf("}");
  if (firstBrace !== -1 && lastBrace > firstBrace) {
    const sliced = candidates[0].slice(firstBrace, lastBrace + 1);
    if (sliced !== candidates[0]) candidates.push(sliced);
  }

  for (const candidate of candidates) {
    try {
      const parsed = JSON.parse(candidate) as Record<string, unknown>;
      if (!parsed || typeof parsed !== "object") continue;

      const items: ChartDatum[] = [];
      if (Array.isArray(parsed.data)) {
        for (const row of parsed.data.slice(0, 20)) {
          if (!row || typeof row !== "object") continue;
          const rec = row as Record<string, unknown>;
          const rawLabel = rec.label ?? rec.name ?? rec.category ?? rec.fund ?? rec.x ?? "";
          const label = typeof rawLabel === "string" ? rawLabel.trim() : String(rawLabel).trim();
          const num = parseNumericValue(rec.value ?? rec.val ?? rec.amount ?? rec.pct ?? rec.y);
          if (label && Number.isFinite(num)) {
            items.push({ label, value: num });
          }
        }
      } else if (Array.isArray(parsed.labels)) {
        const seriesArr = Array.isArray(parsed.series) ? parsed.series : null;
        const firstSeries =
          seriesArr && seriesArr[0] && typeof seriesArr[0] === "object"
            ? (seriesArr[0] as Record<string, unknown>).values
            : null;
        const rawVals = Array.isArray(parsed.values)
          ? parsed.values
          : Array.isArray(firstSeries)
            ? firstSeries
            : null;
        if (rawVals) {
          const limit = Math.min(20, parsed.labels.length, rawVals.length);
          for (let i = 0; i < limit; i += 1) {
            const label = String(parsed.labels[i] ?? "").trim();
            const num = parseNumericValue(rawVals[i]);
            if (label && Number.isFinite(num)) {
              items.push({ label, value: num });
            }
          }
        }
      }

      if (items.length === 0) continue;
      return {
        type: parsed.type === "line" ? "line" : "bar",
        title: typeof parsed.title === "string" && parsed.title.trim() ? parsed.title.trim() : "Chart",
        unit: typeof parsed.unit === "string" ? parsed.unit.trim() : "",
        data: items,
      };
    } catch {
      continue;
    }
  }
  return null;
}

/** Splits citations or prose jammed onto fence lines (e.g. "```[1]." or "}```[1]") onto valid Markdown lines. */
function fixCodeFences(markdown: string): string {
  const lines = markdown.split(/\r?\n/);
  let inFence = false;
  const out: string[] = [];

  for (const line of lines) {
    if (!inFence) {
      const openInline = line.match(/^([ \t]*```[a-zA-Z0-9_-]*)[ \t]+(\S.*)$/);
      if (openInline) {
        const [, fence, rest] = openInline;
        inFence = true;
        out.push(fence);
        const inlineClose = rest.match(/^(.*?)(```)(.*)$/);
        if (inlineClose) {
          if (inlineClose[1].trim()) out.push(inlineClose[1].trimEnd());
          out.push("```");
          if (inlineClose[3].trim()) out.push(inlineClose[3].trimStart());
          inFence = false;
        } else {
          out.push(rest);
        }
        continue;
      }
      if (/^[ \t]*```/.test(line)) {
        inFence = true;
      }
      out.push(line);
      continue;
    }

    const lineCloseWithTrailing = line.match(/^([ \t]*```)(.+)$/);
    if (lineCloseWithTrailing) {
      const [, fence, trailing] = lineCloseWithTrailing;
      out.push(fence);
      if (trailing.trim()) out.push(trailing.trimStart());
      inFence = false;
      continue;
    }

    const inlineClose = line.match(/^(.+?)[ \t]*(```)(.*)$/);
    if (inlineClose) {
      const [, beforeFence, fence, afterFence] = inlineClose;
      if (beforeFence.trim()) out.push(beforeFence);
      out.push(fence);
      if (afterFence.trim()) out.push(afterFence.trimStart());
      inFence = false;
      continue;
    }

    if (/^[ \t]*```[ \t]*$/.test(line)) {
      inFence = false;
    }
    out.push(line);
  }

  return out.join("\n");
}

function wrapBareChartJsonInProse(prose: string): string {
  let result = "";
  let cursor = 0;

  while (cursor < prose.length) {
    const startIdx = prose.indexOf("{", cursor);
    if (startIdx === -1) {
      result += prose.slice(cursor);
      break;
    }

    let depth = 0;
    let inString = false;
    let escaped = false;
    let endIdx = -1;

    for (let i = startIdx; i < prose.length; i += 1) {
      const ch = prose[i];
      if (escaped) {
        escaped = false;
        continue;
      }
      if (ch === "\\" && inString) {
        escaped = true;
        continue;
      }
      if (ch === '"') {
        inString = !inString;
        continue;
      }
      if (!inString) {
        if (ch === "{") depth += 1;
        else if (ch === "}") {
          depth -= 1;
          if (depth === 0) {
            endIdx = i;
            break;
          }
        }
      }
    }

    if (endIdx === -1) {
      result += prose.slice(cursor);
      break;
    }

    const candidate = prose.slice(startIdx, endIdx + 1);
    if (parseChartSpec(candidate) !== null) {
      let prefix = prose.slice(cursor, startIdx);
      prefix = prefix.replace(/(?:^|\n)[ \t]*(?:chart|json)[ \t]*\r?\n[ \t]*$/i, "\n");
      result += `${prefix}\n\`\`\`chart\n${candidate}\n\`\`\`\n`;
      cursor = endIdx + 1;
    } else {
      result += prose.slice(cursor, startIdx + 1);
      cursor = startIdx + 1;
    }
  }

  return result;
}

/** Fixes malformed code fences and wraps raw unfenced JSON chart payloads so visual blocks render cleanly. */
export function normalizeVisualMarkdown(markdown: string): string {
  if (!markdown) return markdown;
  const normalizedFences = markdown.includes("```") ? fixCodeFences(markdown) : markdown;
  if (!normalizedFences.includes("{")) return normalizedFences;
  const segments = normalizedFences.split(/(```[\s\S]*?```)/g);
  return segments
    .map((segment, idx) => (idx % 2 === 1 ? segment : wrapBareChartJsonInProse(segment)))
    .join("");
}

function formatCompactTick(val: number, unit: string): string {
  const suffix = unit === "%" ? "%" : "";
  const abs = Math.abs(val);
  if (abs >= 1_000_000) {
    return `${(val / 1_000_000).toFixed(1).replace(/\.0$/, "")}M${suffix}`;
  }
  if (abs >= 10_000) {
    return `${(val / 1000).toFixed(1).replace(/\.0$/, "")}k${suffix}`;
  }
  if (abs >= 1000) {
    return `${Math.round(val).toLocaleString("en-US")}${suffix}`;
  }
  return `${val.toFixed(2).replace(/\.?0+$/, "")}${suffix}`;
}

function formatDataValue(val: number, unit: string): string {
  const numStr = val.toLocaleString("en-US", {
    minimumFractionDigits: 0,
    maximumFractionDigits: 2,
  });
  const u = unit.trim();
  if (!u) return numStr;
  if (u === "%") return `${numStr}%`;
  const currencyMatch = u.match(/^([₹$€£])(?:\s+(.*))?$/);
  if (currencyMatch) {
    const [, symbol, rest] = currencyMatch;
    return rest ? `${symbol}${numStr} ${rest}` : `${symbol}${numStr}`;
  }
  return `${numStr} ${u}`;
}

function wrapLabelLines(label: string, maxChars: number, maxLines = 3): string[] {
  const words = label.trim().split(/\s+/);
  const lines: string[] = [];
  let current = "";

  for (const word of words) {
    const next = current ? `${current} ${word}` : word;
    if (next.length <= maxChars) {
      current = next;
    } else {
      if (current) lines.push(current);
      if (word.length > maxChars && lines.length < maxLines - 1) {
        current = word.slice(0, maxChars - 1) + "…";
      } else {
        current = word;
      }
    }
    if (lines.length === maxLines) break;
  }

  if (current && lines.length < maxLines) {
    lines.push(
      current.length > maxChars ? `${current.slice(0, Math.max(3, maxChars - 1))}…` : current
    );
  }
  return lines.length ? lines : [label.slice(0, maxChars)];
}

interface DataChartBlockProps {
  rawJson: string;
  isStreaming?: boolean;
}

export function DataChartBlock({ rawJson, isStreaming = false }: DataChartBlockProps) {
  const [showRaw, setShowRaw] = useState(false);
  const spec = useMemo(() => parseChartSpec(rawJson), [rawJson]);
  const trimmed = rawJson.trim();

  if (!spec && !isStreaming) {
    return (
      <pre>
        <code className="language-chart">{rawJson}</code>
      </pre>
    );
  }

  const renderSvgChart = (chart: ChartSpec) => {
    const vals = chart.data.map((d) => d.value);
    const rawMin = Math.min(0, ...vals);
    const rawMax = Math.max(0, ...vals);
    const span = rawMax - rawMin || 1;
    const paddedMin = rawMin < 0 ? rawMin - span * 0.12 : 0;
    const paddedMax = rawMax > 0 ? rawMax + span * 0.16 : rawMax === 0 && rawMin === 0 ? 1 : 0;
    const totalSpan = paddedMax - paddedMin || 1;

    const ticks = [0, 0.25, 0.5, 0.75, 1].map((t) => paddedMin + t * totalSpan);
    const tickLabels = ticks.map((t) => formatCompactTick(t, chart.unit));
    const maxTickLen = Math.max(...tickLabels.map((s) => s.length));

    const width = Math.max(560, chart.data.length * 80);
    const padLeft = Math.max(52, Math.ceil(maxTickLen * 6.8 + 18));
    const padRight = 24;
    const padTop = 30;
    const plotW = width - padLeft - padRight;
    const stepX = plotW / chart.data.length;
    const maxCharsPerLine = Math.max(10, Math.floor((stepX - 12) / 6.2));
    const wrappedLabels = chart.data.map((d) => wrapLabelLines(d.label, maxCharsPerLine, 3));
    const maxLabelLines = Math.max(1, ...wrappedLabels.map((l) => l.length));

    const padBottom = 18 + maxLabelLines * 14;
    const plotH = 175;
    const height = padTop + plotH + padBottom;

    const toY = (v: number) => padTop + ((paddedMax - v) / totalSpan) * plotH;
    const zeroY = toY(0);
    const barW = Math.min(44, Math.max(16, stepX * 0.52));
    const linePoints = chart.data
      .map((d, i) => `${(padLeft + stepX * i + stepX / 2).toFixed(1)},${toY(d.value).toFixed(1)}`)
      .join(" ");

    return (
      <svg
        data-testid="data-chart-svg"
        viewBox={`0 0 ${width} ${height}`}
        className="h-auto w-full select-none"
        role="img"
        aria-label={chart.title}
      >
        {ticks.map((tickVal, idx) => {
          const y = toY(tickVal);
          return (
            <g key={idx}>
              <line
                x1={padLeft}
                y1={y}
                x2={width - padRight}
                y2={y}
                stroke={Math.abs(tickVal) < 1e-9 ? "#D4D4D8" : "#F4F4F5"}
                strokeWidth="1"
              />
              <text
                x={padLeft - 8}
                y={y + 3.5}
                textAnchor="end"
                fontSize="10"
                fontFamily="JetBrains Mono, monospace"
                fill="#71717A"
              >
                {tickLabels[idx]}
              </text>
            </g>
          );
        })}

        {chart.type === "line" && (
          <polyline
            fill="none"
            stroke="#18181B"
            strokeWidth="2.2"
            strokeLinejoin="round"
            strokeLinecap="round"
            points={linePoints}
          />
        )}

        {chart.data.map((d, i) => {
          const cx = padLeft + stepX * i + stepX / 2;
          const yVal = toY(d.value);
          const displayVal = formatDataValue(d.value, chart.unit);
          const lines = wrappedLabels[i];
          const labelBaseY = padTop + plotH + 16;

          const xLabelElement = (
            <text x={cx} y={labelBaseY} textAnchor="middle" fontSize="10" fill="#52525B">
              <title>{d.label}</title>
              {lines.map((line, lIdx) => (
                <tspan key={lIdx} x={cx} dy={lIdx === 0 ? 0 : 13}>
                  {line}
                </tspan>
              ))}
            </text>
          );

          if (chart.type === "line") {
            return (
              <g key={`${i}-${d.label}`}>
                <circle cx={cx} cy={yVal} r="4" fill="#18181B" stroke="#FFFFFF" strokeWidth="1.5">
                  <title>{`${d.label}: ${displayVal}`}</title>
                </circle>
                <text
                  x={cx}
                  y={yVal - 9}
                  textAnchor="middle"
                  fontSize="10"
                  fontFamily="JetBrains Mono, monospace"
                  fill="#27272A"
                >
                  {displayVal}
                </text>
                {xLabelElement}
              </g>
            );
          }

          const barTop = d.value >= 0 ? yVal : zeroY;
          const barH = Math.max(2, Math.abs(yVal - zeroY));
          const valY = d.value >= 0 ? barTop - 6 : barTop + barH + 12;

          return (
            <g key={`${i}-${d.label}`} className="group">
              <rect
                x={cx - barW / 2}
                y={barTop}
                width={barW}
                height={barH}
                rx="4"
                fill="#18181B"
                className="transition-colors hover:fill-emerald-600"
              >
                <title>{`${d.label}: ${displayVal}`}</title>
              </rect>
              <text
                x={cx}
                y={valY}
                textAnchor="middle"
                fontSize="10"
                fontFamily="JetBrains Mono, monospace"
                fill="#27272A"
              >
                {displayVal}
              </text>
              {xLabelElement}
            </g>
          );
        })}
      </svg>
    );
  };

  const headerTitle = spec
    ? spec.unit &&
      spec.unit !== "%" &&
      !spec.title.toLowerCase().includes(spec.unit.toLowerCase())
      ? `${spec.title} (${spec.unit})`
      : spec.title
    : "Chart (streaming...)";

  return (
    <div
      data-testid="data-chart-card"
      className="my-3 overflow-hidden rounded-xl border border-zinc-200/90 bg-white shadow-2xs"
    >
      <VisualCardHeader
        kind="chart"
        title={headerTitle}
        showRaw={showRaw}
        onToggleRaw={() => setShowRaw((prev) => !prev)}
        rawText={trimmed}
      />
      {showRaw || !spec ? (
        <pre className="!my-0 !rounded-none !border-0">
          <code className="language-chart">{trimmed}</code>
        </pre>
      ) : (
        <div className="overflow-x-auto bg-white px-3 py-3">{renderSvgChart(spec)}</div>
      )}
    </div>
  );
}
