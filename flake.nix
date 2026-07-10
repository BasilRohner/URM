{
  description = "Claude in a dev shell";

  inputs = {
	nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
	let
	  system = "x86_64-linux";
	  pkgs = import nixpkgs {
		inherit system;
		config.allowUnfree = true;
	  };
	  claude-code-latest = pkgs.claude-code.overrideAttrs (old: rec {
		version = "2.1.158";
		src = pkgs.fetchurl {
		  url = "https://storage.googleapis.com/claude-code-dist-86c565f3-f756-42ad-8dfa-d59b1c096819/claude-code-releases/version/linux-x64/claude";
		  hash = "sha256-3ScAis1CcAusV2JlLsg/9gS/muB4bU3eVdV6aGYBf74=";
		};
	  });
	in {
	  devShells.${system}.default = pkgs.mkShell {
		packages = [
		  claude-code-latest
		];
	  };
	};
}
