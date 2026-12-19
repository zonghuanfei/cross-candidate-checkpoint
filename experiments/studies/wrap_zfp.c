#include <zfp.h>
#include <stdint.h>
#include <stdlib.h>
/* Device buffers. Dimensions and compressed length are known from each fixed-rate arm. */
size_t rd_zfp(float* x, unsigned char* bytes, size_t len, size_t nx, size_t ny, size_t nz, double rate, int decode) {
  zfp_field* f = nz ? zfp_field_3d(x,zfp_type_float,nx,ny,nz) : zfp_field_2d(x,zfp_type_float,nx,ny);
  bitstream* bs=stream_open(bytes,len);
  zfp_stream* st=zfp_stream_open(bs);
  double actual=zfp_stream_set_rate(st,rate,zfp_type_float,nz?3:2,0);
  size_t n=0;
  if (actual==rate && zfp_stream_set_execution(st,zfp_exec_cuda))
    n=decode?zfp_decompress(st,f):zfp_compress(st,f);
  zfp_stream_close(st);stream_close(bs);zfp_field_free(f);
  return n;
}
