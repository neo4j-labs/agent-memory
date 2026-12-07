MATCH (s:Statement)
WHERE s.userId IS NULL
RETURN labels(s) AS labels, s.text AS text
ORDER BY text
