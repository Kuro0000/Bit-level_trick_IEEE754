# IEEE 754 Bit-Level Trick
Project developed for the "Accelerated Computing Systems M" (*Sistemi di elaborazione accelerata M*) course by Andrea Yang and Matteo Tartaglia.

## Base Code
The foundation is the well-known *fast inverse square root* function, which computes $1/\sqrt{x}$ by operating directly on the bits of a floating-point number.

```c
float Q_rsqrt( float number )
{
	long i;
	float x2, y;
	const float threehalfs = 1.5F;

	x2 = number * 0.5F;
	y  = number;
	i  = * ( long * ) &y;                       // evil floating point bit level hacking
	i  = 0x5f3759df - ( i >> 1 );               // what the fuck?
	y  = * ( float * ) &i;
	y  = y * ( threehalfs - ( x2 * y * y ) );   // 1st iteration
//	y  = y * ( threehalfs - ( x2 * y * y ) );   // 2nd iteration, this can be removed

	return y;
}
```

The trick works because interpreting the bits of a floating-point number—standardized by IEEE 754—as an integer yields its base-2 logarithmic equivalent; this is the core principle behind Quake III's *fast inverse square root*.

## Objective
This project aims to formalize the method, explain why replacing multiplication is not advantageous when hardware FMA is available—and is only beneficial on emulated formats such as FP128—and shift the use case toward the Minkowski distance, where $|d|^p$ requires software library functions.

The project also explores how this trick can be applied in parallel contexts using the SIMD and SIMT paradigms, implementing CUDA and SIMD code in C.
