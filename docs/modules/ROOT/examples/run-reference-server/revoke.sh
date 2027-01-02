umask 077
sed '/"user:sam"/d' tokens.toml > tokens.new && mv tokens.new tokens.toml
