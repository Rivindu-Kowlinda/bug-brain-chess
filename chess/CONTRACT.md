# Chess runtime boundary

The project deliberately does not define a local `chess` Python package because
that would shadow the `python-chess` dependency. Rules, FEN/PGN and move legality
come from `python-chess`; inspectable position and move encodings live in
`encoding`, while the engineered search and agents live in `policy`.
