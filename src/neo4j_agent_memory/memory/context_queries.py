"""Cypher reads used by context assembly."""

_MESSAGE_COUNT = """
MATCH (c:Conversation {session_id: $session_id})-[:HAS_MESSAGE]->(m:Message)
RETURN count(m) AS messages
"""

# NULL sorts last in ascending order, so messages written before ``index``
# existed fall back to their timestamps.
_MESSAGE_INDEX = """
MATCH (c:Conversation {session_id: $session_id})-[:HAS_MESSAGE]->(m:Message)
RETURN m.id AS id, m.role AS role, size(m.content) AS chars,
       toString(m.timestamp) AS timestamp
ORDER BY m.index ASC, m.timestamp ASC, m.id ASC
"""

_ENTITY_INDEX = """
MATCH (c:Conversation {session_id: $session_id})-[:HAS_MESSAGE]->(m:Message)
      -[:MENTIONS]->(e:Entity)
RETURN e.id AS id, e.name AS name, e.type AS type, e.subtype AS subtype,
       collect(DISTINCT m.id) AS message_ids
"""

# The vector indexes cover every session, hence the over-fetch ($fetch).
_VECTOR_MESSAGES = """
CALL db.index.vector.queryNodes('message_embedding_idx', $fetch, $embedding)
YIELD node, score
MATCH (c:Conversation {session_id: $session_id})-[:HAS_MESSAGE]->(node)
RETURN node.id AS id, score
ORDER BY score DESC
LIMIT $limit
"""

_VECTOR_ENTITIES = """
CALL db.index.vector.queryNodes('entity_embedding_idx', $fetch, $embedding)
YIELD node, score
RETURN node.id AS id, score
ORDER BY score DESC
"""

_VECTOR_FACTS = """
CALL db.index.vector.queryNodes('fact_embedding_idx', $fetch, $embedding)
YIELD node, score
WHERE node.session_id = $session_id
RETURN node.id AS id, node.text AS text, node.message_index AS message_index,
       node.said_at AS said_at, node.event_date AS event_date, score
ORDER BY score DESC
LIMIT $limit
"""

_VECTOR_DATED_FACTS = """
CALL db.index.vector.queryNodes('fact_embedding_idx', $fetch, $embedding)
YIELD node, score
WHERE node.session_id = $session_id AND node.event_date IS NOT NULL
RETURN node.id AS id, node.text AS text, node.message_index AS message_index,
       node.said_at AS said_at, node.event_date AS event_date, score
ORDER BY score DESC
LIMIT $limit
"""

# A relationship without a probability was decided outright and counts as 1.0.
_FACT_LINKS = """
MATCH (f:Fact) WHERE f.id IN $ids
MATCH (f)-[r:SUPERSEDED_BY|CONTRADICTS]-(o:Fact)
RETURN type(r) AS type, startNode(r).id AS source, endNode(r).id AS target,
       coalesce(r.probability, 1.0) AS probability,
       o.id AS id, o.text AS text, o.message_index AS message_index,
       o.said_at AS said_at, o.event_date AS event_date
"""

_DECISIONS = """
MATCH (d:Decision {session_id: $session_id})
OPTIONAL MATCH (d)-[r:SUPERSEDED_BY]->(n:Decision)
WITH d, max(CASE WHEN coalesce(r.probability, 1.0) >= $min_probability
                 THEN n.message_index END) AS changed_at
RETURN d.id AS id, d.text AS text, d.chosen AS chosen, d.alternatives AS alternatives,
       d.reason AS reason, d.status AS status, d.message_index AS message_index,
       d.decided_on AS said_at, d.effective_date AS event_date, changed_at,
       CASE WHEN d.embedding IS NULL THEN 0.0
            ELSE vector.similarity.cosine(d.embedding, $embedding) END AS score
"""

_PREFERENCES = """
MATCH (p:Preference {session_id: $session_id})
WHERE NOT (p)-[:SUPERSEDED_BY]->()
RETURN p.id AS id, p.preference AS text, coalesce(p.kind, 'preference') AS kind,
       p.message_index AS message_index,
       CASE WHEN p.embedding IS NULL THEN 0.0
            ELSE vector.similarity.cosine(p.embedding, $embedding) END AS score
"""

_SUMMARIES = """
MATCH (s:Summary {session_id: $session_id})
WHERE coalesce(s.detail, 'stretch') = $detail
RETURN s.start_index AS start_index, s.end_index AS end_index, s.text AS text,
       toString(s.start_time) AS start_time
ORDER BY s.start_index ASC
"""

# Summaries are searched like statements: the stretches of the conversation
# that are about what the question asks.
_VECTOR_SUMMARIES = """
CALL db.index.vector.queryNodes('summary_embedding_idx', $fetch, $embedding)
YIELD node, score
WHERE node.session_id = $session_id AND coalesce(node.detail, 'stretch') = $detail
RETURN node.start_index AS start_index, node.end_index AS end_index, score
ORDER BY score DESC
LIMIT $limit
"""

_VECTOR_COMMUNITIES = """
CALL db.index.vector.queryNodes('community_embedding_idx', $fetch, $embedding)
YIELD node, score
WHERE node.session_id = $session_id AND node.summary IS NOT NULL
OPTIONAL MATCH (node)-[:PARENT_COMMUNITY*]->(ancestor:Community)
RETURN node.id AS id, node.level AS level, node.title AS title, node.summary AS summary,
       node.messages AS messages, node.first_index AS first_index,
       node.last_index AS last_index, collect(ancestor.id) AS ancestors, score
ORDER BY score DESC
LIMIT $limit
"""

_KEYWORD_COMMUNITIES = """
CALL db.index.fulltext.queryNodes('community_summary_fulltext_idx', $query, {limit: $fetch})
YIELD node, score
WHERE node.session_id = $session_id AND node.summary IS NOT NULL
OPTIONAL MATCH (node)-[:PARENT_COMMUNITY*]->(ancestor:Community)
RETURN node.id AS id, node.level AS level, node.title AS title, node.summary AS summary,
       node.messages AS messages, node.first_index AS first_index,
       node.last_index AS last_index, collect(ancestor.id) AS ancestors, score
ORDER BY score DESC
LIMIT $limit
"""

# Keyword search: the full-text indexes cover every session, hence $fetch.
_KEYWORD_MESSAGES = """
CALL db.index.fulltext.queryNodes('message_content_fulltext_idx', $query, {limit: $fetch})
YIELD node, score
MATCH (c:Conversation {session_id: $session_id})-[:HAS_MESSAGE]->(node)
RETURN node.id AS id, score
ORDER BY score DESC
LIMIT $limit
"""

_KEYWORD_FACTS = """
CALL db.index.fulltext.queryNodes('fact_text_fulltext_idx', $query, {limit: $fetch})
YIELD node, score
WHERE node.session_id = $session_id
RETURN node.id AS id, node.text AS text, node.message_index AS message_index,
       node.said_at AS said_at, node.event_date AS event_date, score
ORDER BY score DESC
LIMIT $limit
"""

_MESSAGE_SCORES = """
MATCH (m:Message) WHERE m.id IN $ids AND m.embedding IS NOT NULL
RETURN m.id AS id, vector.similarity.cosine(m.embedding, $embedding) AS score
"""

_ENTITY_SCORES = """
MATCH (e:Entity) WHERE e.id IN $ids AND e.embedding IS NOT NULL
RETURN e.id AS id, vector.similarity.cosine(e.embedding, $embedding) AS score
"""

_COMMUNITY_PEERS = """
MATCH (e:Entity)-[:IN_COMMUNITY]->(:Community)<-[:IN_COMMUNITY]-(peer:Entity)
WHERE e.id IN $ids
RETURN e.id AS entity, peer.id AS peer
"""

_RELATIONS = """
MATCH (a:Entity)-[r:RELATED_TO]->(b:Entity)
WHERE a.id IN $ids OR b.id IN $ids
WITH a, r, b,
     CASE WHEN a.id IN $ids AND b.id IN $ids THEN 1 ELSE 0 END AS both_named,
     coalesce(r.support, 1) AS support
ORDER BY both_named DESC, support DESC, a.name ASC, b.name ASC
LIMIT $limit
RETURN a.id AS a, b.id AS b, r.type AS type, support
"""

_SESSION_RELATIONS = """
MATCH (c:Conversation {session_id: $session_id})-[:HAS_MESSAGE]->(:Message)
      -[:MENTIONS]->(a:Entity)-[r:RELATED_TO]->(b:Entity)
RETURN DISTINCT a.id AS a, b.id AS b, r.type AS type, coalesce(r.support, 1) AS support,
       coalesce(r.source_message_ids, []) AS message_ids
ORDER BY support DESC, a ASC, b ASC, type ASC, message_ids ASC
LIMIT $limit
"""

# The communities the given entities belong to, those that hold more of them first.
_ENTITY_COMMUNITIES = """
MATCH (e:Entity)-[:IN_COMMUNITY]->(c:Community {session_id: $session_id})
WHERE e.id IN $ids AND c.summary IS NOT NULL
OPTIONAL MATCH (c)-[:PARENT_COMMUNITY*]->(ancestor:Community)
WITH c, count(DISTINCT e) AS members, collect(DISTINCT ancestor.id) AS ancestors
RETURN c.id AS id, c.level AS level, c.title AS title, c.summary AS summary,
       c.messages AS messages, c.first_index AS first_index, c.last_index AS last_index,
       ancestors, members, toFloat(members) AS score
ORDER BY members DESC, c.weight DESC
LIMIT $limit
"""

# What the user said about given entities, each statement with how near it is
# to the question and, when a later statement replaced it, where.
_ENTITY_STATEMENTS = """
MATCH (e:Entity)<-[:ABOUT]-(f:Fact {session_id: $session_id})
WHERE e.id IN $ids
OPTIONAL MATCH (f)-[r:SUPERSEDED_BY]->(n:Fact)
WITH e, f, max(CASE WHEN coalesce(r.probability, 1.0) >= $min_probability
                    THEN n.message_index END) AS changed_at
RETURN e.id AS entity, f.id AS id, f.text AS text, f.message_index AS message_index,
       f.said_at AS said_at, f.event_date AS event_date, changed_at,
       CASE WHEN f.embedding IS NULL THEN 0.0
            ELSE vector.similarity.cosine(f.embedding, $embedding) END AS score
"""

_MESSAGE_CONTENT = """
MATCH (m:Message) WHERE m.id IN $ids
RETURN m.id AS id, m.content AS content
"""
