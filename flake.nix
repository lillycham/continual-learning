{
  description = "Continual learning autoresearch benchmark across Transformer, SSM, and RNN architectures";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";

  outputs = { self, nixpkgs }:
    let
      systems = [ "aarch64-darwin" "x86_64-darwin" "aarch64-linux" "x86_64-linux" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      devShells = forAllSystems (pkgs:
        let
          pythonEnv = pkgs.python3.withPackages (ps: [
            ps.numpy
            ps.torch
            ps.pytest
            ps.matplotlib
          ]);
        in
        {
          default = pkgs.mkShell {
            packages = [ pythonEnv ];
            # Fixed symlink so editors keep finding the environment across store updates.
            shellHook = ''
              ln -sfn ${pythonEnv} .python-env
              export PYTHONPATH="$PWD/src''${PYTHONPATH:+:$PYTHONPATH}"
            '';
          };
        });
    };
}
