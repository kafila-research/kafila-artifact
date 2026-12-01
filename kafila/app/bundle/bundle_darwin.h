#import <Cocoa/Cocoa.h>
#import <Security/Security.h>

// appLogInfo and appLogDebug write native messages to the app's Go log.
void appLogInfo(NSString *msg);
void appLogDebug(NSString *msg);

// SystemWidePath is where the app bundle lives once installed for everyone.
extern NSString *SystemWidePath;
void setSystemWidePath(const char *path);

// getAuthorization asks the user for an administrator right, returning NULL
// when they decline or it cannot be granted. The caller frees a non-NULL
// result with AuthorizationFree(ref, kAuthorizationFlagDestroyRights).
AuthorizationRef getAuthorization(NSString *authorizationPrompt,
                                  NSString *right);

// getAppInstallAuthorization is the right to move the app into
// /Applications.
AuthorizationRef getAppInstallAuthorization(void);
