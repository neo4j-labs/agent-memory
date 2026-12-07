MATCH (n {userId: 'alice'})
RETURN labels(n) AS labels, count(*) AS nodes
ORDER BY nodes DESC, labels
