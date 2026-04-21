#import "Pi0Types.h"

#include <stdlib.h>

NSString* const Pi0ErrorDomain = @"Pi0";

static NSMutableArray<NSURL*>* g_compiledURLs = nil;
static dispatch_once_t g_compileCleanupOnce = 0;

static void pi0_cleanup_compiled(void) {
    @autoreleasepool {
        NSFileManager* fm = [NSFileManager defaultManager];
        for (NSURL* u in g_compiledURLs) {
            [fm removeItemAtURL:u error:NULL];
        }
    }
}

void Pi0RegisterCompiledURLForCleanup(NSURL* compiledURL) {
    if (!compiledURL) return;
    dispatch_once(&g_compileCleanupOnce, ^{
        g_compiledURLs = [NSMutableArray array];
        atexit(pi0_cleanup_compiled);
    });
    @synchronized (g_compiledURLs) {
        [g_compiledURLs addObject:compiledURL];
    }
}

MLModel* Pi0CompileAndLoad(NSString* packagePath,
                           MLModelConfiguration* cfg,
                           NSError** error)
{
    NSURL* compiled = [MLModel compileModelAtURL:[NSURL fileURLWithPath:packagePath] error:error];
    if (!compiled) return nil;
    Pi0RegisterCompiledURLForCleanup(compiled);
    return [MLModel modelWithContentsOfURL:compiled configuration:cfg error:error];
}
