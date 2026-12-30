"""Shelves: search for very large collections.

A shelf is one folder with everything that is needed to search and quote a set of files. One builder writes it, and any
number of readers open it, also from a folder that is read-only.

``store``    the files of a shelf, and how a change becomes visible in one step
``reading``  one file to text, in a process of its own
``build``    from a folder of files to a shelf, and back in step after changes
``search``   the best passages of one or more open shelves
``models``   the two small models that are used when they are on this computer
``encode``   from excerpts to vectors, in processes of their own
``meaning``  the vectors on disk, and the ones that are closest to a question
"""
