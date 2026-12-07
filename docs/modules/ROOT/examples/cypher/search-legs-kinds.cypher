// What each kind of search covers, per user: messages, facts, preferences, entities and traces.
// An item with no userId belongs to the shared scope, Scope("").
MATCH (n)
WHERE n:Message OR n:Fact OR n:Preference OR n:Entity OR n:ReasoningTrace
WITH coalesce(n.userId, '(shared)') AS user,
     [label IN labels(n) WHERE label IN ['Message', 'Fact', 'Preference', 'Entity', 'ReasoningTrace']][0] AS kind
RETURN user, kind, count(*) AS items
ORDER BY user, kind
