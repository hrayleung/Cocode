{
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = nixpkgs.legacyPackages.${system};
        postgresql = pkgs.postgresql_18.withPackages (extensions: [ extensions.pgvector ]);
      in {
        devShells.default = pkgs.mkShell {
          buildInputs = [
            pkgs.python313
            pkgs.uv
            postgresql
            pkgs.git
          ];

          shellHook = ''
            export PGDATA="$PWD/.postgres"
            export PGHOST="$PGDATA"

            if [ ! -d "$PGDATA" ]; then
              initdb -D "$PGDATA"
              echo "unix_socket_directories = '$PGDATA'" >> "$PGDATA/postgresql.conf"
              echo "listen_addresses = ''''" >> "$PGDATA/postgresql.conf"
            fi

            export COCOINDEX_DATABASE_URL="postgresql:///cocode?host=$PGDATA"
            [ ! -f ".env" ] && cp .env.example .env 2>/dev/null || true

            echo "✓ Nix dev shell ready"
            echo "Run: uv sync && pg_ctl start -l .postgres/log && createdb cocode"
          '';
        };
      });
}
