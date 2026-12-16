/**
 * Long-term memory operations.
 *
 * Bridge methods (Silver tier) plus Volume 5 / hosted-native methods for
 * entity feedback, history, merge-by-id, graph view, and provenance.
 */

import { NotFoundError, TransportError, ValidationError } from "../errors.js";
import type { Transport } from "../transport/index.js";
import type {
  AddRelationshipOptions,
  Entity,
  EntityFeedbackResult,
  EntityGraph,
  EntityGraphEdge,
  EntityGraphNode,
  ExpandedGraph,
  EntityHistory,
  EntityMention,
  EntityMergeResult,
  EntityRelationshipRef,
  Fact,
  GetEntityByNameOptions,
  GetRelatedEntitiesOptions,
  ListEntitiesOptions,
  Preference,
  Relationship,
  SearchEntitiesOptions,
  SearchPreferencesOptions,
  SetEntityFeedbackOptions,
  UpdateEntityOptions,
  WaitForExtractionOptions,
} from "../types.js";

interface WireEntity {
  id: string;
  name: string;
  type: string;
  subtype?: string | null;
  description?: string | null;
  embedding?: number[] | null;
  canonical_name?: string | null;
  created_at?: string | null;
  updated_at?: string | null;
  confidence?: number | null;
  source_stage?: string | null;
  relationships?: WireEntityRelRef[] | null;
  user_id?: string | null;
  metadata?: Record<string, unknown> | null;
}

/**
 * Hosted NAMS names the type `relationship_type` (with the deprecated alias
 * `rel_type`) and reports each edge relative to the entity (`direction`); the
 * bridge sends `type`.
 */
interface WireEntityRelRef {
  id: string;
  relationship_type?: string | null;
  rel_type?: string | null;
  type?: string | null;
  direction?: string | null;
  target_id: string;
  target_name?: string | null;
  target_type?: string | null;
  confidence?: number | null;
  predicate?: string | null;
  properties?: Record<string, unknown> | null;
}

/**
 * Hosted create response when NAMS resolves-before-create merges the new
 * name onto an existing entity: `{id, resolution: "merged", merged_into,
 * confidence}` — no name/type fields.
 */
interface WireMergedResolution {
  id?: string;
  resolution: string;
  merged_into?: string;
  confidence?: unknown;
  metadata?: Record<string, unknown> | null;
}

interface WirePreference {
  id: string;
  category: string;
  preference: string;
  context?: string | null;
  embedding?: number[] | null;
}

interface WireFact {
  id: string;
  subject: string;
  predicate: string;
  object: string;
  embedding?: number[] | null;
}

interface WireRelationship {
  id: string;
  source_id: string;
  target_id: string;
  relationship_type: string;
  properties?: Record<string, unknown> | null;
  predicate?: string | null;
}

interface WireEntityHistory {
  entity_id: string;
  mentions: WireMention[];
}

interface WireMention {
  conversation_id: string;
  message_id?: string | null;
  content: string;
  timestamp: string;
}

interface WireGraphNode {
  id: string;
  name: string;
  type: string;
}

interface WireGraphEdge {
  id: string;
  source: string;
  target: string;
  type: string;
}

interface WireGraph {
  nodes?: WireGraphNode[];
  edges?: WireGraphEdge[];
}

// NAMS projects unset node properties as JSON null (e.g. `confidence` on a
// manually-created entity) — normalize those to undefined so Entity's
// optional fields stay `T | undefined` at runtime, matching their types.
function toEntity(w: WireEntity): Entity {
  return {
    id: w.id,
    name: w.name,
    type: w.type,
    subtype: w.subtype ?? undefined,
    description: w.description ?? undefined,
    embedding: w.embedding ?? undefined,
    canonicalName: w.canonical_name ?? undefined,
    createdAt: w.created_at ?? "",
    updatedAt: w.updated_at ?? undefined,
    confidence: w.confidence ?? undefined,
    sourceStage: w.source_stage ?? undefined,
    relationships: w.relationships?.map(toRelRef) ?? undefined,
    userId: w.user_id || undefined,
    metadata: w.metadata ?? undefined,
  };
}

function relRefType(w: Record<string, unknown>): string | undefined {
  return [w.relationship_type, w.rel_type, w.type].find(isNonemptyString);
}

function toRelRef(w: WireEntityRelRef): EntityRelationshipRef {
  return {
    id: w.id,
    type: relRefType(w as unknown as Record<string, unknown>) as string,
    direction: w.direction === "out" || w.direction === "in" ? w.direction : undefined,
    targetId: w.target_id,
    targetName: w.target_name ?? undefined,
    targetType: w.target_type ?? undefined,
    confidence: w.confidence ?? undefined,
    // The service sends "" when the type was stored as written.
    predicate: w.predicate || undefined,
    properties: w.properties ?? undefined,
  };
}

function toPreference(w: WirePreference): Preference {
  return {
    id: w.id,
    category: w.category,
    preference: w.preference,
    context: w.context ?? undefined,
    embedding: w.embedding ?? undefined,
  };
}

function toFact(w: WireFact): Fact {
  return {
    id: w.id,
    subject: w.subject,
    predicate: w.predicate,
    object: w.object,
    embedding: w.embedding ?? undefined,
  };
}

function toRelationship(w: WireRelationship): Relationship {
  return {
    id: w.id,
    sourceId: w.source_id,
    targetId: w.target_id,
    relationshipType: w.relationship_type,
    properties: w.properties ?? {},
    predicate: w.predicate || undefined,
  };
}

function toMention(w: WireMention): EntityMention {
  return {
    conversationId: w.conversation_id,
    messageId: w.message_id ?? undefined,
    content: w.content,
    timestamp: w.timestamp,
  };
}

function toGraphNode(w: WireGraphNode): EntityGraphNode {
  return { id: w.id, name: w.name, type: w.type };
}

function toGraphEdge(w: WireGraphEdge): EntityGraphEdge {
  return { id: w.id, source: w.source, target: w.target, type: w.type };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function isNonemptyString(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0;
}

function isConfidence(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 && value <= 1;
}

function isIsoTimestamp(value: unknown): value is string {
  if (typeof value !== "string") return false;
  const parts = /^(\d{4})-(\d{2})-(\d{2})T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$/.exec(value);
  if (!parts || !Number.isFinite(Date.parse(value))) return false;
  const year = Number(parts[1]);
  const month = Number(parts[2]);
  const day = Number(parts[3]);
  const leap = year % 4 === 0 && (year % 100 !== 0 || year % 400 === 0);
  const days = [31, leap ? 29 : 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
  return month >= 1 && month <= 12 && day >= 1 && day <= days[month - 1]!;
}

function requireMergedField(valid: boolean, field: string): asserts valid {
  if (!valid) throw new ValidationError(`Invalid merged entity response: ${field}`);
}

/** Validate populated fields before deciding whether an incomplete GET can fall back. */
function mergedEntityDetail(detail: unknown, mergedId: string): WireEntity | undefined {
  if (detail === undefined || detail === null) return undefined;
  requireMergedField(isRecord(detail), "expected an entity object");
  if ("id" in detail) {
    requireMergedField(isNonemptyString(detail.id) && detail.id === mergedId, "canonical id");
  }
  if ("type" in detail) requireMergedField(isNonemptyString(detail.type), "type");
  if (detail.name !== undefined && detail.name !== null) {
    requireMergedField(typeof detail.name === "string", "name");
  }
  if ("created_at" in detail) {
    requireMergedField(isIsoTimestamp(detail.created_at), "created_at");
  }
  if (detail.updated_at != null) {
    requireMergedField(isIsoTimestamp(detail.updated_at), "updated_at");
  }
  for (const field of ["subtype", "description", "canonical_name", "source_stage"]) {
    if (detail[field] != null) requireMergedField(typeof detail[field] === "string", field);
  }
  if (detail.confidence != null) requireMergedField(isConfidence(detail.confidence), "confidence");
  if (detail.embedding != null) {
    requireMergedField(
      Array.isArray(detail.embedding) &&
        detail.embedding.every((value) => typeof value === "number" && Number.isFinite(value)),
      "embedding",
    );
  }
  if (detail.metadata != null) requireMergedField(isRecord(detail.metadata), "metadata");
  if (detail.relationships != null) {
    requireMergedField(Array.isArray(detail.relationships), "relationships");
    for (const ref of detail.relationships) {
      requireMergedField(isRecord(ref), "relationship reference");
      for (const field of ["id", "target_id"]) {
        requireMergedField(isNonemptyString(ref[field]), `relationship ${field}`);
      }
      requireMergedField(relRefType(ref) !== undefined, "relationship type");
      if (ref.direction != null) {
        requireMergedField(ref.direction === "out" || ref.direction === "in", "relationship direction");
      }
      for (const field of ["target_name", "target_type", "predicate"]) {
        if (ref[field] != null) {
          requireMergedField(typeof ref[field] === "string", `relationship ${field}`);
        }
      }
      if (ref.confidence != null) {
        requireMergedField(isConfidence(ref.confidence), "relationship confidence");
      }
      if (ref.properties != null) {
        requireMergedField(isRecord(ref.properties), "relationship properties");
      }
    }
  }
  if (!isNonemptyString(detail.name)) return undefined;
  requireMergedField(isNonemptyString(detail.id), "missing canonical id");
  requireMergedField(isNonemptyString(detail.type), "missing type");
  return detail as unknown as WireEntity;
}

export class LongTermMemory {
  constructor(private readonly transport: Transport) {}

  // ---- Silver tier (bridge) ----------------------------------------------

  async addEntity(
    name: string,
    entityType: string,
    options?: {
      description?: string;
      /**
       * Hosted service: the user whose memory the entity belongs to. It is
       * deduplicated only against that user's entities. Omitted, the entity
       * is shared and deduplicated only against shared ones.
       */
      userId?: string;
    },
  ): Promise<Entity> {
    const wire = await this.transport.request<WireEntity | WireMergedResolution>("add_entity", {
      name,
      entity_type: entityType,
      type: entityType,
      description: options?.description,
      userId: options?.userId,
    });
    // NAMS resolves-before-create: a sufficiently similar name merges onto an
    // existing entity and the response carries no name/type — follow up with
    // a GET for the canonical merged-into record.
    if (wire && typeof wire === "object" && "resolution" in wire && wire.resolution === "merged") {
      return this.resolveMergedEntity(wire, name, entityType);
    }
    return toEntity(wire as WireEntity);
  }

  /**
   * Turn a `resolution: "merged"` create response into the canonical Entity.
   *
   * A 404 or an empty/missing-name canonical response falls back to request
   * fields, provided the response includes a valid merge identifier. Other
   * failures propagate. A fallback's createdAt is its local construction
   * time; metadata.nams_resolution records whether fallback was necessary.
   */
  private async resolveMergedEntity(
    wire: WireMergedResolution,
    name: string,
    entityType: string,
  ): Promise<Entity> {
    const mergedId = [wire.merged_into, wire.id].find(
      (value) => value != null && !(typeof value === "string" && value.trim() === ""),
    );
    requireMergedField(isNonemptyString(mergedId), "missing merge identifier");
    if (wire.metadata != null) requireMergedField(isRecord(wire.metadata), "metadata");

    let detail: unknown;
    try {
      detail = await this.transport.request<unknown>("get_entity", { entity_id: mergedId });
    } catch (error) {
      const isNotFound =
        error instanceof NotFoundError ||
        (error instanceof TransportError && error.statusCode === 404);
      if (!isNotFound) throw error;
    }
    const canonical = mergedEntityDetail(detail, mergedId);
    const canonicalMetadata = isRecord(detail) && isRecord(detail.metadata) ? detail.metadata : undefined;
    const entity = canonical ?? {
      id: mergedId,
      name,
      type: entityType.toLowerCase(),
      created_at: new Date().toISOString(),
    };
    return toEntity({
      ...entity,
      metadata: {
        ...wire.metadata,
        ...canonicalMetadata,
        nams_resolution: {
          resolution: "merged",
          merged_into: mergedId,
          ...(wire.confidence == null ? {} : { merge_confidence: wire.confidence }),
          fallback: canonical === undefined,
        },
      },
    });
  }

  async addPreference(
    category: string,
    preference: string,
    options?: { context?: string },
  ): Promise<Preference> {
    const wire = await this.transport.request<WirePreference>("add_preference", {
      category,
      preference,
      context: options?.context,
    });
    return toPreference(wire);
  }

  async addFact(subject: string, predicate: string, obj: string): Promise<Fact> {
    const wire = await this.transport.request<WireFact>("add_fact", {
      subject,
      predicate,
      obj,
    });
    return toFact(wire);
  }

  async searchEntities(query: string, options?: SearchEntitiesOptions): Promise<Entity[]> {
    const wire = await this.transport.request<WireEntity[]>("search_entities", {
      query,
      type: options?.type,
      limit: options?.limit ?? 10,
      userId: options?.userId,
    });
    return wire.map(toEntity);
  }

  /**
   * Poll entity search until async extraction has caught up, or time out.
   *
   * NAMS extracts entities in a background pipeline, so writes return before
   * the entities are searchable. This helper lets application and test code
   * await consistency explicitly instead of racing a fixed delay.
   *
   * Provide one of:
   * - `predicate` — called with the current results; return true when satisfied.
   * - `expectedNames` — succeed once every name appears (case-insensitive).
   *   **Recommended**: NAMS entity search is vector/nearest-neighbor, so a
   *   `minResults` threshold is satisfied almost immediately on a non-empty
   *   workspace; prefer `expectedNames`/`predicate` to confirm a *specific*
   *   extraction landed.
   * - otherwise — succeed once at least `minResults` entities match.
   *
   * Returns `true` if satisfied within `timeoutMs`, `false` on timeout.
   * Validation and transport errors propagate to the caller.
   */
  async waitForExtraction(options: WaitForExtractionOptions): Promise<boolean> {
    const {
      query,
      expectedNames,
      minResults = 1,
      predicate,
      timeoutMs = 30_000,
      intervalMs = 1_000,
    } = options;
    const q = query ?? (expectedNames && expectedNames.length > 0 ? expectedNames[0] : undefined);
    if (q === undefined && predicate === undefined) {
      throw new ValidationError(
        "waitForExtraction requires one of: query, expectedNames, or predicate.",
      );
    }
    const want = (expectedNames ?? []).map((n) => n.toLowerCase());
    const fetch = Math.max(minResults, want.length, options.limit ?? 10);
    const deadline = Date.now() + timeoutMs;
    for (;;) {
      const results = await this.searchEntities(q ?? "", { limit: fetch });
      let ok: boolean;
      if (predicate !== undefined) {
        ok = predicate(results);
      } else if (want.length > 0) {
        const found = new Set(results.map((e) => e.name.toLowerCase()));
        ok = want.every((n) => found.has(n));
      } else {
        ok = results.length >= minResults;
      }
      if (ok) return true;
      if (Date.now() >= deadline) return false;
      await new Promise((r) => setTimeout(r, intervalMs));
    }
  }

  async searchPreferences(
    query: string,
    options?: SearchPreferencesOptions,
  ): Promise<Preference[]> {
    const wire = await this.transport.request<WirePreference[]>("search_preferences", {
      query,
      category: options?.category,
      limit: options?.limit ?? 10,
    });
    return wire.map(toPreference);
  }

  /**
   * Look up an entity by name. On the hosted service the match follows the
   * resolver (case, punctuation and corporate suffixes are ignored, aliases
   * count), one name can match entities of several types, and the best match
   * is returned.
   */
  async getEntityByName(name: string, options?: GetEntityByNameOptions): Promise<Entity | null> {
    const wire = await this.transport.request<WireEntity | null>("get_entity_by_name", {
      name,
      type: options?.type,
      userId: options?.userId,
    });
    return wire ? toEntity(wire) : null;
  }

  async getRelatedEntities(
    entityId: string,
    options?: GetRelatedEntitiesOptions,
  ): Promise<Entity[]> {
    const wire = await this.transport.request<WireEntity[]>("get_related_entities", {
      entity_id: entityId,
      relationship_type: options?.relationshipType,
      depth: options?.depth ?? 1,
    });
    return wire.map(toEntity);
  }

  async addRelationship(
    sourceId: string,
    targetId: string,
    relationshipType: string,
    options?: AddRelationshipOptions,
  ): Promise<Relationship> {
    const wire = await this.transport.request<WireRelationship>("add_relationship", {
      source_id: sourceId,
      target_id: targetId,
      relationship_type: relationshipType,
      properties: options?.properties,
      userId: options?.userId,
    });
    return toRelationship(wire);
  }

  async mergeDuplicateEntities(
    sourceId: string,
    targetId: string,
    options?: { canonicalName?: string },
  ): Promise<Entity> {
    const wire = await this.transport.request<WireEntity>("merge_duplicate_entities", {
      source_id: sourceId,
      target_id: targetId,
      canonical_name: options?.canonicalName,
    });
    return toEntity(wire);
  }

  // ---- Volume 5 / hosted-native methods -----------------------------------

  /** List all entities, optionally filtered by entity type. */
  async listEntities(options?: ListEntitiesOptions): Promise<Entity[]> {
    const wire = await this.transport.request<WireEntity[]>("list_entities", {
      type: options?.type,
      limit: options?.limit,
    });
    return wire.map(toEntity);
  }

  /**
   * Fetch one entity (with relationships) by id. With `userId` (hosted service),
   * an entity outside that user's memory is not found, and only relationships
   * to that user's entities are returned.
   */
  async getEntity(entityId: string, options?: { userId?: string }): Promise<Entity> {
    const wire = await this.transport.request<WireEntity>("get_entity", {
      entity_id: entityId,
      userId: options?.userId,
    });
    return toEntity(wire);
  }

  /** Update an existing entity's name and/or description.
   *
   * The hosted PUT /v1/entities/{id} returns `{status: "updated"}` rather
   * than the full entity, so when the response lacks an `id` we follow up
   * with a GET to keep the SDK contract — "update returns the updated
   * Entity". Bridge transports return the entity directly, so we tolerate
   * both shapes.
   */
  async updateEntity(entityId: string, options: UpdateEntityOptions): Promise<Entity> {
    const wire = await this.transport.request<WireEntity | { status: string }>(
      "update_entity",
      {
        entity_id: entityId,
        name: options.name,
        description: options.description,
      },
    );
    if (wire && typeof wire === "object" && "id" in wire && (wire as WireEntity).id) {
      return toEntity(wire as WireEntity);
    }
    return this.getEntity(entityId);
  }

  /** Delete an entity and its relationships. */
  async deleteEntity(entityId: string): Promise<void> {
    await this.transport.request("delete_entity", { entity_id: entityId });
  }

  /** Score an entity 0-1 and optionally mark it human-confirmed. */
  async setEntityFeedback(
    entityId: string,
    options: SetEntityFeedbackOptions,
  ): Promise<EntityFeedbackResult> {
    const result = await this.transport.request<{ id: string; updated: boolean }>(
      "set_entity_feedback",
      {
        entity_id: entityId,
        user_score: options.userScore,
        confirmed: options.confirmed,
      },
    );
    return { id: result.id, updated: result.updated };
  }

  /** All cross-conversation mentions of this entity. */
  async getEntityHistory(entityId: string): Promise<EntityHistory> {
    const wire = await this.transport.request<WireEntityHistory>("get_entity_history", {
      entity_id: entityId,
    });
    return {
      entityId: wire.entity_id,
      mentions: (wire.mentions ?? []).map(toMention),
    };
  }

  /** Merge `sourceId` into `targetId`, leaving a SAME_AS provenance link. */
  async mergeEntities(sourceId: string, targetId: string): Promise<EntityMergeResult> {
    const wire = await this.transport.request<{
      source_id: string;
      target_id: string;
      status: string;
    }>("merge_entities", {
      source_id: sourceId,
      target_id: targetId,
    });
    return { sourceId: wire.source_id, targetId: wire.target_id, status: wire.status };
  }

  /** Full-graph view of all entities + edges. Pair with NVL for visualization. */
  async getEntityGraph(): Promise<EntityGraph> {
    const wire = await this.transport.request<WireGraph>("get_entity_graph", {});
    return {
      nodes: (wire.nodes ?? []).map(toGraphNode),
      edges: (wire.edges ?? []).map(toGraphEdge),
    };
  }

  /**
   * Expand one entity's 1-hop neighborhood for graph visualization. Returns the
   * canonical-resolved neighbors of `nodeId`, excluding any ids in `loadedIds`
   * (pass the ids already on screen to fetch only the delta).
   */
  async expandGraph(nodeId: string, loadedIds: string[] = []): Promise<ExpandedGraph> {
    const raw = await this.transport.request<{ nodes?: unknown[]; edges?: unknown[] }>(
      "expand_graph",
      { body: { nodeId, loadedIds } },
    );
    return {
      nodes: (raw.nodes ?? []) as ExpandedGraph["nodes"],
      edges: (raw.edges ?? []) as ExpandedGraph["edges"],
    };
  }
}
