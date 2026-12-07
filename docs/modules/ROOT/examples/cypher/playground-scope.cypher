MATCH (n)
RETURN n.userId AS userId, labels(n) AS labels, count(*) AS nodes
ORDER BY userId, nodes DESC, labels
