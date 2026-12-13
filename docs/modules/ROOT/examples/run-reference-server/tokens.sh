umask 077
digest=$(python -c 'import getpass, hashlib; print(hashlib.sha256(getpass.getpass("Agent token: ").encode()).hexdigest())')
cat > tokens.toml <<EOF
[[tokens]]
hash = "sha256:$digest"
principal = { id = "desk", kind = "agent" }
team = "red"
grants = [
  { space = "org:",       permission = "read" },
  { space = "agent:desk", permission = "write" },
  { space = "team:red",   permission = "read" },
  { space = "user:sam",   permission = "write" },
]
EOF
unset digest
