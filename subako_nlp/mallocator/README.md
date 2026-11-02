# MAllocator

MAllocator is an allocator that uses `new T[]` under the hood, allocating chunks
of `T` objects of pre-defined size.

MAllocator allows object re-use.

It automatically calls `.clear()` or `.Clear()` on `T`, whichever is defined,
before returning the object (except for primitive types).
