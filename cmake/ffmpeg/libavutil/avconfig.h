/**
 *  @file cmake/ffmpeg/libavutil/avconfig.h
 *  @author Ash Vardanian
 *  @date December 6, 2026
 *  @brief The one header FFmpeg's configure generates, as it reads on every target UForm
 *      builds its codecs for: little-endian, with fast unaligned loads.
 */
#ifndef AVUTIL_AVCONFIG_H
#define AVUTIL_AVCONFIG_H
#define AV_HAVE_BIGENDIAN      0
#define AV_HAVE_FAST_UNALIGNED 1
#endif /* AVUTIL_AVCONFIG_H */
