"""
    This file contains the logic responsible for managing the entire game, it
    - represents the 9 x 9 board
    - tracks whose turn it is
    - finds legal moves
    - apply moves
    - checks captures
    - detects victories and draws
    it will rely on the existing java engine for tablut provided by unibo when possible, by creating python interfaces that delegate the actual work to the java apis
"""