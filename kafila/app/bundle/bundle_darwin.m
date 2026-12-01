#import "bundle_darwin.h"
#import <Cocoa/Cocoa.h>
#import <Security/Security.h>

void goLogInfo(const char *msg);
void goLogDebug(const char *msg);

void appLogInfo(NSString *msg) {
    NSLog(@"%@", msg);
    goLogInfo([msg UTF8String]);
}

void appLogDebug(NSString *msg) {
    NSLog(@"%@", msg);
    goLogDebug([msg UTF8String]);
}

NSString *SystemWidePath = nil;

void setSystemWidePath(const char *path) {
    SystemWidePath = [NSString stringWithUTF8String:path];
}

AuthorizationRef getAuthorization(NSString *authorizationPrompt,
                                  NSString *right) {
    AuthorizationRef authRef = NULL;
    OSStatus err = AuthorizationCreate(NULL, kAuthorizationEmptyEnvironment,
                                       kAuthorizationFlagDefaults, &authRef);
    if (err != errAuthorizationSuccess) {
        appLogInfo([NSString
            stringWithFormat:@"failed to create authorization reference: status %d", err]);
        return NULL;
    }
    NSString *bundleIdentifier = [[NSBundle mainBundle] bundleIdentifier];
    NSString *rightNameString =
        [NSString stringWithFormat:@"%@.%@", bundleIdentifier, right];
    const char *rightName = [rightNameString UTF8String];
    appLogDebug([NSString stringWithFormat:@"requesting right %@", rightNameString]);

    if (AuthorizationRightGet(rightName, NULL) == errAuthorizationDenied) {
        // Create the right, since it does not exist yet.
        if (AuthorizationRightSet(
                authRef, rightName,
                (__bridge CFTypeRef _Nonnull)(
                    @(kAuthorizationRuleAuthenticateAsAdmin)),
                (__bridge CFStringRef _Nullable)(authorizationPrompt), NULL,
                NULL) != errAuthorizationSuccess) {
            appLogInfo([NSString stringWithFormat:@"failed to set right %@", rightNameString]);
            AuthorizationFree(authRef, kAuthorizationFlagDestroyRights);
            return NULL;
        }
    }
    AuthorizationItem rightItem = {
        .name = rightName, .valueLength = 0, .value = NULL, .flags = 0};
    AuthorizationRights rights = {.count = 1, .items = &rightItem};
    AuthorizationFlags flags =
        (AuthorizationFlags)(kAuthorizationFlagExtendRights |
                             kAuthorizationFlagInteractionAllowed);

    err = AuthorizationCopyRights(authRef, &rights, NULL, flags, NULL);
    if (err != errAuthorizationSuccess) {
        if (err == errAuthorizationCanceled) {
            appLogInfo(@"user cancelled authorization");
        } else {
            appLogInfo([NSString
                stringWithFormat:@"failed to grant authorization: status %d", err]);
        }
        AuthorizationFree(authRef, kAuthorizationFlagDestroyRights);
        return NULL;
    }
    return authRef;
}

AuthorizationRef getAppInstallAuthorization(void) {
    NSString *name = [[SystemWidePath lastPathComponent] stringByDeletingPathExtension];
    return getAuthorization(
        [NSString stringWithFormat:
            @"%@ needs additional permission to move itself into Applications", name],
        @"systemApplication");
}
