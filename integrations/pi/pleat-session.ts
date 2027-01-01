import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

const PLEAT_PROVIDER = (process.env.PLEAT_PROVIDER || "pleat").trim() || "pleat";
const DEFAULT_PROXY_URL = "http://127.0.0.1:8123/v1";
const TOOL_FETCH_TIMEOUT_MS = 30_000;
const MAX_TRACKED_CALLS = 256;

function parseTimeoutEnv(name: string, fallback: number, allowZero: boolean): number {
	const raw = process.env[name];
	if (raw === undefined || raw.trim() === "") {
		return fallback;
	}
	const parsed = Number(raw.trim());
	if (!Number.isFinite(parsed)) {
		return fallback;
	}
	if (allowZero && parsed === 0) {
		return 0;
	}
	return parsed > 0 ? Math.floor(parsed) : fallback;
}

const MAX_BASH_TIMEOUT_SEC = parseTimeoutEnv("PLEAT_MAX_BASH_TIMEOUT_SEC", 900, false);
const RAW_DEFAULT_BASH_TIMEOUT_SEC = parseTimeoutEnv("PLEAT_DEFAULT_BASH_TIMEOUT_SEC", 120, true);
const DEFAULT_BASH_TIMEOUT_SEC =
	RAW_DEFAULT_BASH_TIMEOUT_SEC === 0
		? 0
		: Math.min(RAW_DEFAULT_BASH_TIMEOUT_SEC, MAX_BASH_TIMEOUT_SEC);

const PLEAT_TOOL_NAMES = [
	"pleat_search_episodes",
	"pleat_read_episode",
	"pleat_zoom_node",
	"pleat_update_memory",
] as const;

type PleatToolName = (typeof PLEAT_TOOL_NAMES)[number];

const PLEAT_TOOL_SET = new Set<string>(PLEAT_TOOL_NAMES);

interface PleatToolEnvelope<T = Record<string, unknown>> {
	session_id: string;
	tool: string;
	status_note: string;
	result: T;
}

interface SearchHit {
	episode_id: string;
	topic: string;
	raw_chars: number;
	match_type?: string;
	retracted?: boolean;
	retract_reason?: string | null;
	snippet: string;
}

interface SearchResult {
	query: string;
	hits: SearchHit[];
}

interface ReadResult {
	episode_id?: string;
	topic?: string;
	raw_path?: string;
	offset_chars?: number;
	returned_chars?: number;
	total_chars?: number;
	has_more?: boolean;
	next_offset?: number | null;
	retracted?: boolean;
	retract_reason?: string | null;
	content?: string;
	error?: string;
	available_episodes?: string[];
}

interface ZoomChild {
	kind?: string;
	node_id?: string;
	episode_id?: string;
	level?: number;
	ep_range?: string;
	title?: string;
	topic?: string;
	summary?: string;
	artifacts?: string[];
	raw_chars?: number;
	retracted?: boolean;
	retract_reason?: string | null;
	digest?: Record<string, unknown>;
}

interface ZoomResult {
	node_id?: string;
	level?: number;
	ep_range?: string;
	title?: string;
	summary?: string;
	artifacts?: string[];
	retracted?: boolean;
	retract_reason?: string | null;
	children?: ZoomChild[];
	error?: string;
	available_nodes?: string[];
}

interface UpdateMemoryResult {
	ok: boolean;
	updated: string[];
	plan_version?: number | null;
	retracted?: string[];
	plan_path: string;
	invariants_path?: string;
	ledger_path: string;
}

function getProxyBaseUrl(): string {
	const raw = (process.env.PLEAT_URL || DEFAULT_PROXY_URL).trim().replace(/\/+$/, "");
	if (!raw) {
		return DEFAULT_PROXY_URL;
	}
	return raw.endsWith("/v1") ? raw : `${raw}/v1`;
}

function buildFetchSignal(parentSignal: AbortSignal | undefined): AbortSignal {
	const timeoutSignal = AbortSignal.timeout(TOOL_FETCH_TIMEOUT_MS);
	if (!parentSignal) {
		return timeoutSignal;
	}
	if (typeof AbortSignal.any === "function") {
		return AbortSignal.any([parentSignal, timeoutSignal]);
	}
	return parentSignal;
}

function toolErrorResponse(
	tool: PleatToolName,
	sessionId: string,
	error: string,
	status?: number,
) {
	return {
		content: [{ type: "text" as const, text: error }],
		details: { tool, sessionId, status, error },
		isError: true,
	};
}

function formatStringList(val: unknown, limit: number): string[] {
	if (!Array.isArray(val)) {
		return [];
	}
	return val
		.filter((v): v is string => typeof v === "string" && v.trim().length > 0)
		.map((v) => v.trim())
		.slice(0, limit);
}

function formatRejectedList(val: unknown, limit: number): string[] {
	if (!Array.isArray(val)) {
		return [];
	}
	const out: string[] = [];
	for (const item of val.slice(0, limit)) {
		if (typeof item === "string" && item.trim()) {
			out.push(item.trim());
		} else if (item && typeof item === "object") {
			const obj = item as { approach?: unknown; why_rejected?: unknown };
			const app = typeof obj.approach === "string" ? obj.approach.trim() : "";
			const why = typeof obj.why_rejected === "string" ? obj.why_rejected.trim() : "";
			if (app) {
				out.push(why ? `${app} (${why})` : app);
			}
		}
	}
	return out;
}

async function callPleatTool<T>(
	ctx: ExtensionContext,
	toolName: PleatToolName,
	params: Record<string, unknown>,
	signal: AbortSignal | undefined,
): Promise<
	| { ok: true; envelope: PleatToolEnvelope<T> }
	| { ok: false; error: string; status?: number; sessionId: string }
> {
	if (ctx.model?.provider !== PLEAT_PROVIDER) {
		return {
			ok: false,
			error: `Pleat tool '${toolName}' is only active when using provider '${PLEAT_PROVIDER}'.`,
			sessionId: "",
		};
	}

	const sessionId = ctx.sessionManager.getSessionId();
	if (!sessionId) {
		return {
			ok: false,
			error: "No active Pi session ID available for Pleat tool call.",
			sessionId: "",
		};
	}

	if (signal?.aborted) {
		return {
			ok: false,
			error: "Pleat tool call aborted.",
			sessionId,
		};
	}

	const url = `${getProxyBaseUrl()}/pleat/sessions/${encodeURIComponent(sessionId)}/tools/${toolName}`;
	const headers: Record<string, string> = { "Content-Type": "application/json" };
	const authToken = (process.env.PLEAT_AUTH_TOKEN || "").trim();
	if (authToken) {
		headers["Authorization"] = `Bearer ${authToken}`;
	}

	let response: Response;
	try {
		response = await fetch(url, {
			method: "POST",
			headers,
			body: JSON.stringify(params ?? {}),
			signal: buildFetchSignal(signal),
		});
	} catch (err) {
		const message = err instanceof Error ? err.message : String(err);
		return {
			ok: false,
			error: `Failed to reach Pleat at ${url}: ${message}`,
			sessionId,
		};
	}

	const rawText = await response.text();
	let parsed: unknown;
	try {
		parsed = rawText ? JSON.parse(rawText) : {};
	} catch {
		return {
			ok: false,
			error: `Pleat returned invalid JSON (HTTP ${response.status}): ${rawText.slice(0, 300)}`,
			status: response.status,
			sessionId,
		};
	}

	if (!response.ok) {
		const errMsg =
			typeof parsed === "object" && parsed !== null && "error" in parsed
				? String((parsed as { error: unknown }).error)
				: rawText.slice(0, 300) || `HTTP ${response.status}`;
		return {
			ok: false,
			error: `Pleat error (HTTP ${response.status}): ${errMsg}`,
			status: response.status,
			sessionId,
		};
	}

	if (
		typeof parsed !== "object" ||
		parsed === null ||
		!("result" in parsed) ||
		typeof (parsed as { result: unknown }).result !== "object" ||
		(parsed as { result: unknown }).result === null
	) {
		return {
			ok: false,
			error: `Pleat returned malformed response envelope (missing 'result' object).`,
			status: response.status,
			sessionId,
		};
	}

	return { ok: true, envelope: parsed as PleatToolEnvelope<T> };
}

export default function pleatSessionExtension(pi: ExtensionAPI) {
	// Track bash tool calls capped by the Pleat guardrail so timeout errors can explain
	// how to explicitly opt into a longer timeout when legitimately needed.
	const defaultCappedCalls = new Map<string, { cappedSec: number; startedAtMs: number }>();

	const syncPleatTools = (provider: string | undefined): void => {
		const isPleat = provider === PLEAT_PROVIDER;
		const active = pi.getActiveTools();

		if (isPleat) {
			const missing = PLEAT_TOOL_NAMES.filter((name) => !active.includes(name));
			if (missing.length > 0) {
				pi.setActiveTools([...active, ...missing]);
			}
		} else {
			const hasAny = active.some((name) => PLEAT_TOOL_SET.has(name));
			if (hasAny) {
				pi.setActiveTools(active.filter((name) => !PLEAT_TOOL_SET.has(name)));
			}
		}
	};

	pi.registerTool({
		name: "pleat_search_episodes",
		label: "Search Episodes",
		defaultActive: false,
		description:
			"Search archived raw episode transcripts from earlier in this Pleat " +
			"(supports exact code symbols, file paths, flags, SHAs, and natural-language queries). " +
			"Use this instead of guessing exact details from digests.",
		promptSnippet: "Search archived raw episode transcripts in this Pleat",
		annotations: {
			readOnlyHint: true,
			destructiveHint: false,
			idempotentHint: true,
			openWorldHint: false,
		},
		parameters: Type.Object({
			query: Type.String({
				description: "Search query (exact symbol, filename, error string, or topic).",
			}),
			limit: Type.Optional(
				Type.Integer({
					description: "Max matching episodes to return (1-15, default 5).",
					minimum: 1,
					maximum: 15,
				}),
			),
		}),
		async execute(_toolCallId, params, signal, _onUpdate, ctx) {
			const res = await callPleatTool<SearchResult>(
				ctx,
				"pleat_search_episodes",
				params,
				signal,
			);
			if (!res.ok) {
				return toolErrorResponse("pleat_search_episodes", res.sessionId, res.error, res.status);
			}

			const { envelope } = res;
			const result = envelope.result;
			const hits = Array.isArray(result.hits) ? result.hits : [];

			let text: string;
			if (hits.length === 0) {
				text = `No archived episodes matched "${result.query ?? params.query}".`;
			} else {
				const lines = [
					`Found ${hits.length} archived episode(s) for "${result.query ?? params.query}":`,
				];
				for (const hit of hits) {
					const matchSuffix = hit.match_type ? `, ${hit.match_type}` : "";
					const retSuffix = hit.retracted
						? ` [RETRACTED: ${hit.retract_reason ?? "superseded"}]`
						: "";
					lines.push(
						`\n- ${hit.episode_id}: ${hit.topic} (${hit.raw_chars} chars${matchSuffix})${retSuffix}\n  ${hit.snippet}`,
					);
				}
				text = lines.join("\n");
			}

			return {
				content: [{ type: "text", text }],
				details: {
					tool: envelope.tool,
					sessionId: envelope.session_id,
					statusNote: envelope.status_note,
					query: result.query ?? params.query,
					hitCount: hits.length,
					hits,
				},
			};
		},
	});

	pi.registerTool({
		name: "pleat_read_episode",
		label: "Read Episode",
		defaultActive: false,
		description:
			"Read verbatim text from an archived episode log (e.g. EP_0001) by character offset. " +
			"Use after pleat_search_episodes or pleat_zoom_node to inspect exact details.",
		promptSnippet: "Read verbatim text from an archived Pleat episode by character offset",
		annotations: {
			readOnlyHint: true,
			destructiveHint: false,
			idempotentHint: true,
			openWorldHint: false,
		},
		parameters: Type.Object({
			episode_id: Type.String({
				description: "Episode ID such as EP_0001.",
			}),
			offset_chars: Type.Optional(
				Type.Integer({
					description: "Character offset to start reading from (default 0).",
					minimum: 0,
				}),
			),
			max_chars: Type.Optional(
				Type.Integer({
					description: "Max characters to read (default 8000, max 24000).",
					minimum: 256,
					maximum: 24000,
				}),
			),
		}),
		async execute(_toolCallId, params, signal, _onUpdate, ctx) {
			const res = await callPleatTool<ReadResult>(
				ctx,
				"pleat_read_episode",
				params,
				signal,
			);
			if (!res.ok) {
				return toolErrorResponse("pleat_read_episode", res.sessionId, res.error, res.status);
			}

			const { envelope } = res;
			const result = envelope.result;
			if (result.error) {
				const avail = Array.isArray(result.available_episodes) ? result.available_episodes : [];
				const text = `${result.error}\nAvailable episodes: ${avail.length > 0 ? avail.join(", ") : "none"}`;
				return {
					content: [{ type: "text", text }],
					details: {
						tool: envelope.tool,
						sessionId: envelope.session_id,
						statusNote: envelope.status_note,
						error: result.error,
						availableEpisodes: avail,
					},
					isError: true,
				};
			}

			const offset = result.offset_chars ?? 0;
			const returned = result.returned_chars ?? (result.content?.length ?? 0);
			const total = result.total_chars ?? returned;
			const rangeEnd = offset + returned;
			const moreNote = result.has_more ? `, next_offset=${result.next_offset}` : ", EOF";
			const retNote = result.retracted
				? ` [RETRACTED: ${result.retract_reason ?? "superseded"}]`
				: "";
			const header = `=== ${result.episode_id}: ${result.topic} (chars ${offset}..${rangeEnd}/${total}${moreNote})${retNote} ===`;
			const text = `${header}\n\n${result.content ?? ""}`;

			return {
				content: [{ type: "text", text }],
				details: {
					tool: envelope.tool,
					sessionId: envelope.session_id,
					statusNote: envelope.status_note,
					episodeId: result.episode_id,
					topic: result.topic,
					rawPath: result.raw_path,
					offsetChars: offset,
					returnedChars: returned,
					totalChars: total,
					hasMore: Boolean(result.has_more),
					nextOffset: result.next_offset ?? null,
					retracted: Boolean(result.retracted),
				},
			};
		},
	});

	pi.registerTool({
		name: "pleat_zoom_node",
		label: "Zoom Memory Tree Node",
		defaultActive: false,
		description:
			"Expand a collapsed chapter or epoch node (e.g. N1_0001 or N2_0001) from <memory_tree> " +
			"into its child nodes or full episode digests.",
		promptSnippet: "Expand a collapsed Pleat memory tree node into its children",
		annotations: {
			readOnlyHint: true,
			destructiveHint: false,
			idempotentHint: true,
			openWorldHint: false,
		},
		parameters: Type.Object({
			node_id: Type.String({
				description: "Tree node ID such as N1_0001 or N2_0001.",
			}),
		}),
		async execute(_toolCallId, params, signal, _onUpdate, ctx) {
			const res = await callPleatTool<ZoomResult>(ctx, "pleat_zoom_node", params, signal);
			if (!res.ok) {
				return toolErrorResponse("pleat_zoom_node", res.sessionId, res.error, res.status);
			}

			const { envelope } = res;
			const result = envelope.result;
			if (result.error) {
				const avail = Array.isArray(result.available_nodes) ? result.available_nodes : [];
				const text = `${result.error}\nAvailable nodes: ${avail.length > 0 ? avail.join(", ") : "none"}`;
				return {
					content: [{ type: "text", text }],
					details: {
						tool: envelope.tool,
						sessionId: envelope.session_id,
						statusNote: envelope.status_note,
						error: result.error,
						availableNodes: avail,
					},
					isError: true,
				};
			}

			const lines: string[] = [
				`=== ${result.node_id} (${result.ep_range ?? ""}): ${result.title ?? ""} ===`,
				result.retracted
					? `Status: RETRACTED (${result.retract_reason ?? "superseded"})`
					: `Summary: ${result.summary ?? ""}`,
			];
			const children = Array.isArray(result.children) ? result.children : [];
			for (const ch of children) {
				if (ch.kind === "tree_node") {
					const tag = ch.retracted
						? ` [RETRACTED: ${ch.retract_reason ?? "superseded"}]`
						: "";
					const arts = formatStringList(ch.artifacts, 5);
					const artLine = arts.length > 0 ? `\n  Artifacts: ${arts.join(", ")}` : "";
					lines.push(
						`\n- [${ch.node_id} ${ch.ep_range ?? ""}] ${ch.title ?? ""}${tag}\n  ${ch.summary ?? ""}${artLine}`,
					);
				} else {
					const tag = ch.retracted
						? ` [RETRACTED: ${ch.retract_reason ?? "superseded"}]`
						: "";
					const d = ch.digest ?? {};
					const parts: string[] = [
						`\n- [${ch.episode_id}] ${ch.topic ?? ""} (${ch.raw_chars ?? 0} chars)${tag}`,
					];
					if (typeof d.goal === "string" && d.goal.trim()) {
						parts.push(`  Goal: ${d.goal.trim()}`);
					}
					if (typeof d.outcome === "string" && d.outcome.trim()) {
						parts.push(`  Outcome: ${d.outcome.trim()}`);
					}
					const decs = formatStringList(d.decisions, 5);
					if (decs.length > 0) {
						parts.push(`  Decisions: ${decs.join("; ")}`);
					}
					const rejs = formatRejectedList(d.rejected_approaches, 5);
					if (rejs.length > 0) {
						parts.push(`  Rejected: ${rejs.join("; ")}`);
					}
					const arts = formatStringList(d.artifacts, 6);
					if (arts.length > 0) {
						parts.push(`  Artifacts: ${arts.join(", ")}`);
					}
					const opens = formatStringList(d.open_questions, 3);
					if (opens.length > 0) {
						parts.push(`  Open: ${opens.join("; ")}`);
					}
					lines.push(parts.join("\n"));
				}
			}

			return {
				content: [{ type: "text", text: lines.join("\n") }],
				details: {
					tool: envelope.tool,
					sessionId: envelope.session_id,
					statusNote: envelope.status_note,
					nodeId: result.node_id,
					childCount: children.length,
					result,
				},
			};
		},
	});

	pi.registerTool({
		name: "pleat_update_memory",
		label: "Update Memory",
		defaultActive: false,
		description:
			"Persist high-level strategic updates into pinned PLAN.md, replace/prune bounded INVARIANTS.md, " +
			"append entries to LEDGER.md, or tombstone/retract invalidated episodes or tree nodes so dead " +
			"work cannot leak into future context.",
		promptSnippet:
			"Update PLAN.md / INVARIANTS.md, append LEDGER.md bullets, or retract invalidated episodes",
		annotations: {
			readOnlyHint: false,
			destructiveHint: false,
			idempotentHint: false,
			openWorldHint: false,
		},
		parameters: Type.Object({
			plan_md: Type.Optional(
				Type.String({
					description: "Optional full replacement Markdown for PLAN.md (keep concise, <=40 lines).",
				}),
			),
			invariants_md: Type.Optional(
				Type.String({
					description:
						"Optional full replacement Markdown for INVARIANTS.md (active constraints, verified facts, and active rejected approaches).",
				}),
			),
			ledger_heading: Type.Optional(
				Type.String({
					description: "Short heading for a new LEDGER.md entry (e.g. 'KV Cache Strategy').",
				}),
			),
			ledger_bullets: Type.Optional(
				Type.Array(Type.String(), {
					description: "Decision, preference, or rejected-approach bullets to append to LEDGER.md.",
				}),
			),
			retract_ids: Type.Optional(
				Type.Array(Type.String(), {
					description: "Episode or tree node IDs to tombstone (e.g. ['EP_0001', 'EP_0002'] or ['N1_0001']).",
				}),
			),
			retract_reason: Type.Optional(
				Type.String({
					description: "Reason why retract_ids were invalidated/superseded.",
				}),
			),
			superseded_by: Type.Optional(
				Type.String({
					description: "Optional replacement commit SHA, episode ID, or node ID.",
				}),
			),
		}),
		async execute(_toolCallId, params, signal, _onUpdate, ctx) {
			const res = await callPleatTool<UpdateMemoryResult>(
				ctx,
				"pleat_update_memory",
				params,
				signal,
			);
			if (!res.ok) {
				return toolErrorResponse("pleat_update_memory", res.sessionId, res.error, res.status);
			}

			const { envelope } = res;
			const result = envelope.result;
			const updated = Array.isArray(result.updated) ? result.updated : [];
			const lines = [
				envelope.status_note,
				`Updated: ${updated.length > 0 ? updated.join(", ") : "no changes"}`,
				`PLAN.md: ${result.plan_path}`,
			];
			if (result.invariants_path) {
				lines.push(`INVARIANTS.md: ${result.invariants_path}`);
			}
			lines.push(`LEDGER.md: ${result.ledger_path}`);

			return {
				content: [{ type: "text", text: lines.join("\n") }],
				details: {
					tool: envelope.tool,
					sessionId: envelope.session_id,
					statusNote: envelope.status_note,
					ok: Boolean(result.ok),
					updated,
					planVersion: result.plan_version ?? null,
					retracted: result.retracted ?? [],
					planPath: result.plan_path,
					invariantsPath: result.invariants_path ?? null,
					ledgerPath: result.ledger_path,
				},
			};
		},
	});

	// Runaway bash guardrail — strictly scoped to `pleat` sessions (set
	// PLEAT_DEFAULT_BASH_TIMEOUT_SEC=0 to disable).
	// - If `timeout` is omitted or <= 0, inject a safe default cap (default 120s).
	// - If `timeout` exceeds MAX_BASH_TIMEOUT_SEC (default 900s), clamp it.
	// Kills accidental unbounded loops automatically while allowing genuinely long builds
	// (e.g. `cargo build`, full test suites) when declared explicitly.
	pi.on("tool_call", (event, ctx) => {
		if (
			DEFAULT_BASH_TIMEOUT_SEC === 0 ||
			ctx.model?.provider !== PLEAT_PROVIDER ||
			event.toolName !== "bash" ||
			!event.input ||
			typeof event.input !== "object"
		) {
			return;
		}
		const input = event.input as { command?: string; timeout?: number };
		const rawTimeout = input.timeout;
		if (typeof rawTimeout !== "number" || !Number.isFinite(rawTimeout) || rawTimeout <= 0) {
			input.timeout = DEFAULT_BASH_TIMEOUT_SEC;
			if (defaultCappedCalls.size >= MAX_TRACKED_CALLS) {
				const oldestKey = defaultCappedCalls.keys().next().value;
				if (oldestKey !== undefined) {
					defaultCappedCalls.delete(oldestKey);
				}
			}
			defaultCappedCalls.set(event.toolCallId, {
				cappedSec: DEFAULT_BASH_TIMEOUT_SEC,
				startedAtMs: Date.now(),
			});
		} else if (rawTimeout > MAX_BASH_TIMEOUT_SEC) {
			input.timeout = MAX_BASH_TIMEOUT_SEC;
		}
	});

	pi.on("tool_result", (event, ctx) => {
		if (event.toolName !== "bash") {
			return;
		}
		const tracked = defaultCappedCalls.get(event.toolCallId);
		if (!tracked) {
			return;
		}
		defaultCappedCalls.delete(event.toolCallId);
		if (ctx.model?.provider !== PLEAT_PROVIDER || !event.isError) {
			return;
		}
		const elapsedSec = (Date.now() - tracked.startedAtMs) / 1000;
		const combined = (event.content || [])
			.map((c) => (c.type === "text" ? c.text : ""))
			.join("\n");
		// Only attribute the timeout to the guardrail if elapsed wall-clock time is near the cap
		// (avoids false positives on fast network commands printing "Connection timed out").
		if (elapsedSec >= tracked.cappedSec * 0.85 && /timed?\s*out/i.test(combined)) {
			const note =
				`\n\n[pleat-guardrail] This bash call hit the default ${tracked.cappedSec}s safety timeout. ` +
				`Check for unbounded loops/sweeps first; if the command is genuinely long-running ` +
				`(e.g. full build or test suite), re-run with an explicit \`timeout\` parameter ` +
				`(up to ${MAX_BASH_TIMEOUT_SEC}s) and state why it needs longer.`;
			return {
				content: [...event.content, { type: "text" as const, text: note }],
			};
		}
	});

	pi.on("session_start", (_event, ctx) => {
		defaultCappedCalls.clear();
		syncPleatTools(ctx.model?.provider);
	});

	pi.on("session_switch", (_event, ctx) => {
		defaultCappedCalls.clear();
		syncPleatTools(ctx.model?.provider);
	});

	pi.on("model_select", (event) => {
		syncPleatTools(event.model?.provider);
	});

	pi.on("before_agent_start", (_event, ctx) => {
		syncPleatTools(ctx.model?.provider);
	});

	pi.on("session_before_compact", (event, ctx) => {
		// Cancel proactive threshold compaction so pleat manages rolling folds,
		// but allow manual `/compact` and emergency hard-overflow recovery.
		if (
			ctx.model?.provider === PLEAT_PROVIDER &&
			event.reason !== "manual" &&
			event.reason !== "overflow"
		) {
			return { cancel: true };
		}
	});

	pi.on("before_provider_headers", (event, ctx) => {
		if (ctx.model?.provider !== PLEAT_PROVIDER) {
			return;
		}
		const sessionId = ctx.sessionManager.getSessionId();
		if (sessionId) {
			event.headers["x-session-id"] = sessionId;
		}
		event.headers["x-pleat-client-tools"] = "1";
	});
}
